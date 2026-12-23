using System;
using System.Linq;
using AGXUnity;
using AGXUnity.Collide;
using AGXUnity.Model;
using UnityEditor;
using UnityEngine;
using Body = AGXUnity.RigidBody;
using Object = UnityEngine.Object;

namespace ExcavatorModel.Editor
{
    public static class ExcavatorPhysicsSetup
    {
        public const string PrefabPath = "Assets/import/excavator/卡特365_v3.prefab";
        private const string Folder = "Assets/import/excavator/Physics/";
        private const string Reference = "Packages/com.algoryx.agxunity.machines.cat365/Physics/Excavator CAT 365 ";
        private const string RunningGear = "AGX Running Gear";

        [MenuItem("Tools/Excavator Physics/Configure Imported CAT365")]
        public static void Apply()
        {
            if (EditorApplication.isPlaying)
                throw new InvalidOperationException("Configure the prefab outside Play mode.");

            var properties = Copy<TrackProperties>("Track Properties");
            var trackSteel = Copy<ShapeMaterial>("Track SM");
            var friction = Copy<FrictionModel>("Track FM");
            var shovelSettings = Copy<DeformableTerrainShovelSettings>("Shovel Settings");
            var rollerSteel = Create<ShapeMaterial>("Roller Steel");
            var driveSteel = Create<ShapeMaterial>("Drive Wheel Steel");
            var bucketSteel = Create<ShapeMaterial>("Bucket Steel");
            var testGround = Create<ShapeMaterial>("Test Ground");
            trackSteel.Density = 7700f;
            rollerSteel.Density = 7700f;
            driveSteel.Density = 7700f;
            bucketSteel.Density = 7700f;
            // The full-size preload and merge lock bind the smaller chain.
            // Let the routing solver place the shoes without preload.
            properties.OnInitializeTransformNodesToWheelsEnabled = false;
            properties.OnInitializeMergeNodesToWheelsEnabled = false;
            properties.HingeRangeEnabled = false;
            properties.HingeComplianceTranslational = Vector3.one * 8e-9f;
            properties.HingeComplianceRotational = Vector2.one * 8e-8f;
            properties.MinStabilizingHingeNormalForce = 0f;
            properties.StabilizingHingeFrictionParameter = 0f;
            shovelSettings.ToothLength = .027f;
            shovelSettings.ToothRadius = new RangeReal(.0012f, .0055f);
            shovelSettings.NoMergeExtensionDistance = .04f;
            shovelSettings.PenetrationDepthThreshold = .016f;
            EditorUtility.SetDirty(trackSteel);
            EditorUtility.SetDirty(rollerSteel);
            EditorUtility.SetDirty(driveSteel);
            EditorUtility.SetDirty(bucketSteel);
            EditorUtility.SetDirty(shovelSettings);
            EditorUtility.SetDirty(properties);

            var root = PrefabUtility.LoadPrefabContents(PrefabPath);
            try
            {
                var oldGear = root.transform.Find(RunningGear);
                if (oldGear != null)
                    Object.DestroyImmediate(oldGear.gameObject);
                var bodies = root.GetComponentsInChildren<Body>(true).ToDictionary(b => b.name);
                var joints = root.GetComponentsInChildren<Constraint>(true).ToDictionary(j => j.name);
                var control = root.GetComponent<ExcavatorPhysics>() ?? root.AddComponent<ExcavatorPhysics>();
                var chassis = control.Undercarriage = bodies["底盘120"];
                chassis.MotionControl = control.EnableTravel ? agx.RigidBody.MotionControl.DYNAMICS : agx.RigidBody.MotionControl.STATIC;
                foreach (var shape in chassis.GetComponentsInChildren<Shape>(true))
                {
                    if (shape.GetComponentInParent<Body>() != chassis)
                        continue;
                    shape.CollisionsEnabled = false;
                    shape.EnableMassProperties = false;
                }

                var gear = Child(root.transform, RunningGear);
                // Collision shapes and wheel bodies are children of the CAD chassis,
                // so they follow both placement of the prefab and its rigid-body motion.
                var chassisShell = chassis.transform.Find("AGX Chassis Shell");
                if (chassisShell != null)
                    Object.DestroyImmediate(chassisShell.gameObject);
                var shell = Child(chassis.transform, "AGX Chassis Shell");
                AddBox(root.transform, shell, "Center Carriage", new Vector3(0f, -.357f, -.058f),
                    new Vector3(.145f, .047f, .22f), null);
                AddBox(root.transform, shell, "Left Track Frame", new Vector3(-.196f, -.405f, -.058f),
                    new Vector3(.021f, .023f, .155f), null);
                AddBox(root.transform, shell, "Right Track Frame", new Vector3(.196f, -.405f, -.058f),
                    new Vector3(.021f, .023f, .155f), null);

                // Sprocket and idler centers fit the existing 0.65 m long CAD track
                // outline. The return rollers run just inside that outline.
                (control.LeftTrack, control.LeftDrive) =
                    CreateTrack(root.transform, gear, chassis, "Left", -.2f, trackSteel, rollerSteel, driveSteel, properties);
                (control.RightTrack, control.RightDrive) =
                    CreateTrack(root.transform, gear, chassis, "Right", .2f, trackSteel, rollerSteel, driveSteel, properties);

                control.Swing = joints["Hinge3"];
                control.Boom = joints["Prismatic35"];
                control.Stick = joints["Prismatic39"];
                control.Bucket = joints["Prismatic43"];
                control.BucketLink = bodies["连杆片"];
                control.BucketCylinderBarrels = new[] { bodies["液压缸 (1)"], bodies["液压缸 (3)"] };
                ConfigureMotor(control.Swing, 850f);
                ConfigurePair(control.Boom, joints["Prismatic37"], 7500f, .047f);
                ConfigurePair(control.Stick, joints["Prismatic41"], 3800f, .055f);
                ConfigurePair(control.Bucket, joints["Prismatic45"], 1350f, .030f);

                // The imported pins are CAD detail bodies with no joints or visuals.
                foreach (var pin in bodies.Values.Where(body => body.name.StartsWith("销轴", StringComparison.Ordinal)))
                {
                    pin.MotionControl = agx.RigidBody.MotionControl.STATIC;
                    foreach (var shape in pin.GetComponentsInChildren<Shape>(true))
                        shape.CollisionsEnabled = false;
                }

                var bucket = bodies["铲斗"];
                foreach (var shape in bucket.GetComponentsInChildren<Shape>(true))
                    shape.Material = bucketSteel;
                var shovel = bucket.GetComponent<DeformableTerrainShovel>() ??
                    bucket.gameObject.AddComponent<DeformableTerrainShovel>();
                // CAD-aligned width axis corrected for the initial slew of the arm.
                shovel.TopEdge = Edge(root.transform, bucket.transform, .103f, -.289f, .795f);
                shovel.CuttingEdge = Edge(root.transform, bucket.transform, .099f, -.450f, .672f);
                var edgeCenter = (shovel.CuttingEdge.Start.Position + shovel.CuttingEdge.End.Position) * .5f;
                var toothTip = edgeCenter + root.transform.TransformDirection(new Vector3(0f, -.025f, -.015f));
                // Project the estimated tooth axis onto the blade's perpendicular plane.
                toothTip = edgeCenter + Vector3.ProjectOnPlane(toothTip - edgeCenter, shovel.CuttingEdge.Direction);
                shovel.ToothDirection = Line.Create(bucket.gameObject, bucket.transform.InverseTransformPoint(edgeCenter),
                    bucket.transform.InverseTransformPoint(toothTip));
                shovel.Settings = shovelSettings;
                shovel.HasTeeth = true;
                if (!shovel.HasValidateEdges())
                    throw new InvalidOperationException("The shovel blade geometry is invalid.");
                control.Shovel = shovel;
                control.Contacts = new[]
                {
                    Contact("Track Roller Contact", trackSteel, rollerSteel, friction, 0f),
                    Contact("Track Drive Contact", trackSteel, driveSteel, friction, .55f),
                    Contact("Track Ground Contact", trackSteel, testGround, friction, .8f),
                    Contact("Bucket Ground Contact", bucketSteel, testGround, friction, .65f)
                };

                if (!PrefabUtility.SaveAsPrefabAsset(root, PrefabPath))
                    throw new InvalidOperationException("Could not save the excavator prefab.");
            }
            finally
            {
                PrefabUtility.UnloadPrefabContents(root);
            }
            AssetDatabase.SaveAssets();
        }

        private static Line Edge(Transform root, Transform bucket, float halfWidth, float y, float forward)
        {
            var cad = Quaternion.Euler(0, -8.65f, 0);
            Vector3 a = root.TransformPoint(cad * new Vector3(-.0098f - halfWidth, y, forward));
            Vector3 b = root.TransformPoint(cad * new Vector3(-.0098f + halfWidth, y, forward));
            return Line.Create(bucket.gameObject, bucket.InverseTransformPoint(a), bucket.InverseTransformPoint(b));
        }

        private static (Track, Constraint) CreateTrack(Transform root, Transform gear, Body chassis,
            string label, float x, ShapeMaterial steel, ShapeMaterial rollerSteel, ShapeMaterial driveSteel,
            TrackProperties properties)
        {
            var side = Child(gear, label + " Track");
            var track = side.gameObject.AddComponent<Track>();
            track.NumberOfNodes = 52;
            track.Width = .100f;
            track.Thickness = .010f;
            track.InitialTensionDistance = 0f;
            track.Properties = properties;
            track.Material = steel;
            var sprocket = AddWheel(root, side, chassis, track, "Sprocket", new Vector3(x, -.408f, -.306f),
                .077f, driveSteel, TrackWheelModel.Sprocket);
            AddWheel(root, side, chassis, track, "Idler", new Vector3(x, -.408f, .188f),
                .077f, rollerSteel, TrackWheelModel.Idler);
            AddWheel(root, side, chassis, track, "Return Roller 1", new Vector3(x, -.351f, -.144f),
                .021f, rollerSteel, TrackWheelModel.Roller);
            AddWheel(root, side, chassis, track, "Return Roller 2", new Vector3(x, -.351f, .025f),
                .021f, rollerSteel, TrackWheelModel.Roller);
            AddWheel(root, side, chassis, track, "Road Roller 1", new Vector3(x, -.454f, -.18f),
                .031f, rollerSteel, TrackWheelModel.Roller);
            AddWheel(root, side, chassis, track, "Road Roller 2", new Vector3(x, -.454f, .06f),
                .031f, rollerSteel, TrackWheelModel.Roller);
            ConfigureMotor(sprocket, 48f);
            return (track, sprocket);
        }

        private static Constraint AddWheel(Transform root, Transform parent, Body chassis, Track track,
            string name, Vector3 position, float radius, ShapeMaterial material, TrackWheelModel model)
        {
            var wheel = Child(parent, name);
            wheel.SetPositionAndRotation(root.TransformPoint(position),
                root.rotation * Quaternion.LookRotation(Vector3.up, Vector3.right));
            var shape = wheel.gameObject.AddComponent<Cylinder>();
            shape.Height = .076f;
            shape.Radius = radius;
            shape.Material = material;
            // AGX associates wheel behavior with its rigid body. Each roller
            // therefore has its own bearing, as in the CAT365 reference.
            wheel.gameObject.AddComponent<Body>();

            var frame = wheel.gameObject.AddComponent<TrackWheel>();
            frame.Frame.SetParent(wheel.gameObject, false);
            frame.Frame.LocalPosition = Vector3.zero;
            frame.Frame.LocalRotation = Quaternion.identity;
            frame.Radius = radius;
            frame.Model = model;
            track.Add(frame);

            Vector3 axis = root.TransformDirection(Vector3.right);
            var joint = Constraint.Create(ConstraintType.Hinge,
                ConstraintFrame.CreateWorld(wheel.gameObject, wheel.position, axis),
                ConstraintFrame.CreateWorld(chassis.gameObject, wheel.position, axis));
            if (joint == null)
                throw new InvalidOperationException("Could not create " + name + " hinge.");
            joint.name = name + " Joint";
            joint.transform.SetParent(parent, true);
            joint.SetCompliance(1e-8f);
            joint.SetDamping(.05f);
            joint.CollisionsState = Constraint.ECollisionsState.DisableRigidBody1VsRigidBody2;
            return joint;
        }

        private static void ConfigureMotor(Constraint joint, float force)
        {
            joint.GetController<LockController>().Enable = false;
            var motor = joint.GetController<TargetSpeedController>();
            motor.Enable = true;
            motor.LockAtZeroSpeed = true;
            motor.Speed = 0f;
            motor.Compliance = 1e-8f;
            motor.Damping = .06f;
            motor.ForceRange = new RangeReal(-force, force);
        }

        private static void ConfigurePair(Constraint primary, Constraint follower, float force, float travel)
        {
            ConfigureMotor(primary, force);
            // The second cylinder belongs to the same closed linkage and follows
            // mechanically. A second position controller would fight the first.
            follower.GetController<TargetSpeedController>().Enable = false;
            follower.GetController<LockController>().Enable = false;
            foreach (var joint in new[] { primary, follower })
            {
                var range = joint.GetController<RangeController>();
                range.Enable = true;
                range.Range = new RangeReal(-travel, travel);
                range.Compliance = 1e-8f;
                range.Damping = .06f;
            }
        }

        private static Transform Child(Transform parent, string name)
        {
            var child = new GameObject(name).transform;
            child.SetParent(parent, false);
            return child;
        }

        private static void AddBox(Transform root, Transform parent, string name,
            Vector3 center, Vector3 half, ShapeMaterial material)
        {
            var child = Child(parent, name);
            child.SetPositionAndRotation(root.TransformPoint(center), root.rotation);
            var shape = child.gameObject.AddComponent<Box>();
            shape.HalfExtents = half;
            shape.Material = material;
            shape.EnableMassProperties = false;
        }

        private static T Copy<T>(string role) where T : ScriptAsset
        {
            var path = Folder + role + ".asset";
            var asset = AssetDatabase.LoadAssetAtPath<T>(path);
            if (asset)
                return asset;
            var source = AssetDatabase.LoadAssetAtPath<T>(Reference + role + ".asset");
            if (!source)
                throw new InvalidOperationException("Reference asset missing: " + role);
            asset = Object.Instantiate(source);
            asset.name = role;
            AssetDatabase.CreateAsset(asset, path);
            return asset;
        }

        private static T Create<T>(string name) where T : ScriptAsset
        {
            var path = Folder + name + ".asset";
            var asset = AssetDatabase.LoadAssetAtPath<T>(path);
            if (asset)
                return asset;
            asset = ScriptAsset.Create<T>();
            asset.name = name;
            AssetDatabase.CreateAsset(asset, path);
            return asset;
        }

        private static ContactMaterial Contact(string name, ShapeMaterial first, ShapeMaterial second,
            FrictionModel friction, float coefficient)
        {
            var contact = Create<ContactMaterial>(name);
            contact.Material1 = first;
            contact.Material2 = second;
            contact.FrictionModel = friction;
            contact.FrictionCoefficients = new Vector2(coefficient, coefficient);
            contact.YoungsModulus = 1e8f;
            contact.Damping = .15f;
            contact.Restitution = 0f;
            EditorUtility.SetDirty(contact);
            return contact;
        }
    }
}
