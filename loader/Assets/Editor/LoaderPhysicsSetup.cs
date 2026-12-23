#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using AgxBody = AGXUnity.RigidBody;
using Shape = AGXUnity.Collide.Shape;

/// <summary>Repeatable AGX configuration for Assets/import/loader/loader.prefab.</summary>
public static class LoaderPhysicsSetup
{
    public const string PrefabPath = "Assets/import/loader/loader.prefab";
    public const string PhysicsFolder = "Assets/import/loader/Physics";
    public const string TestScene = PhysicsFolder + "/LoaderPhysicsValidation.unity";
    private const string ReferenceData = "Assets/import/AGX_loader/wheel_loader_DL300_Data/";

    [MenuItem("Tools/Loader Physics/Configure Imported Loader")]
    public static void Configure()
    {
        if (EditorApplication.isPlaying)
            throw new InvalidOperationException("Configure in edit mode.");
        Directory.CreateDirectory("PhysicsSetupBackups");
        if (!File.Exists("PhysicsSetupBackups/loader.prefab.original"))
            File.Copy(PrefabPath, "PhysicsSetupBackups/loader.prefab.original");
        var scenePath = SceneManager.GetActiveScene().path;
        if (!string.IsNullOrEmpty(scenePath) && !File.Exists("PhysicsSetupBackups/scene.unity.original"))
            File.Copy(scenePath, "PhysicsSetupBackups/scene.unity.original");

        var frontTire = CopyAsset<ShapeMaterial>(ReferenceData + "wheel_loader_DL300_ShapeMaterial.asset",
            "DoosanDL300FrontTireMaterial", "LoaderFrontTire");
        var rearTire = CopyAsset<ShapeMaterial>(ReferenceData + "wheel_loader_DL300_ShapeMaterial.asset",
            "DoosanDL300RearTireMaterial", "LoaderRearTire");
        var bucketMaterial = CopyAsset<ShapeMaterial>(ReferenceData + "wheel_loader_DL300_ShapeMaterial.asset",
            "DoosanDL300BucketMaterial", "LoaderBucket");
        var terrain = UnityEngine.Object.FindObjectOfType<DeformableTerrain>();
        var ground = GetGround(terrain);
        var friction = AssetDatabase.LoadAssetAtPath<FrictionModel>(PhysicsFolder + "/LoaderFriction.asset");
        if (friction == null) {
            friction = ScriptAsset.Create<FrictionModel>();
            friction.Type = FrictionModel.EType.IterativeProjectedFriction;
            friction.SolveType = FrictionModel.ESolveType.Split;
            AssetDatabase.CreateAsset(friction, PhysicsFolder + "/LoaderFriction.asset");
        }
        var surfaces = new[] { ground, terrain != null ? terrain.Material : null,
            terrain != null ? terrain.ParticleMaterial : null }.Where(x => x != null).Distinct().ToArray();
        var contacts = surfaces.SelectMany(surface => new[] {
            Contact(frontTire, surface, friction, 1, 4e8f),
            Contact(rearTire, surface, friction, 1, 4e8f),
            Contact(bucketMaterial, surface, friction, 0.5f, 2e9f)
        }).ToArray();
        var settings = CopyAsset<DeformableTerrainShovelSettings>(
            "Assets/import/AGX_loader/Physics/Wheel Loader DL300 ShovelProperties.asset",
            "Wheel Loader DL300 ShovelProperties", "LoaderShovelSettings");
        // The target bucket is 0.65 m wide, compared with the reference's 2.9 m.
        float scale = 0.65f / 2.9f;
        settings.NumberOfTeeth = 6;
        settings.ToothLength = 0.15f * scale;
        settings.ToothRadius = new RangeReal(0.015f * scale, 0.075f * scale);
        settings.NoMergeExtensionDistance = 0.5f * scale;
        settings.PenetrationDepthThreshold = 0.2f * scale;
        EditorUtility.SetDirty(settings);

        var root = PrefabUtility.LoadPrefabContents(PrefabPath);
        try {
            var bodies = root.GetComponentsInChildren<AgxBody>().ToDictionary(b => b.name);
            var constraints = root.GetComponentsInChildren<Constraint>().ToDictionary(c => c.name);
            foreach (var c in constraints.Values) {
                c.SetCompliance(1e-8f);
                c.SetDamping(0.05f);
                c.CollisionsState = Constraint.ECollisionsState.DisableRigidBody1VsRigidBody2;
            }
            // The source mechanism omits this pin. The position agrees with both
            // the URDF boom joint and the mesh's concentric 14.63 mm pivot bore.
            var pivot = root.transform.TransformPoint(new Vector3(-0.132066f, 0.012629f, 0.0319885f));
            // Use the exact imported arm axis; rounded axes can lock a closed linkage.
            var axis = constraints["Hinge25"].AttachmentPair.ReferenceFrame.Rotation * Vector3.forward;
            Constraint pin;
            if (!constraints.TryGetValue("BoomBaseHinge", out pin)) {
                pin = Constraint.Create(ConstraintType.Hinge,
                    ConstraintFrame.CreateWorld(bodies["动臂"].gameObject, pivot, axis),
                    ConstraintFrame.CreateWorld(bodies["前车架"].gameObject, pivot, axis));
                if (pin == null)
                    throw new InvalidOperationException("Unable to create boom pin.");
                pin.name = "BoomBaseHinge";
                pin.transform.SetParent(root.transform, false);
                pin.SetCompliance(1e-8f);
                pin.SetDamping(0.05f);
                pin.CollisionsState = Constraint.ECollisionsState.DisableRigidBody1VsRigidBody2;
            }
            pin.AttachmentPair.Synchronized = false;
            pin.AttachmentPair.ReferenceFrame = ConstraintFrame.CreateWorld(bodies["动臂"].gameObject, pivot, axis);
            pin.AttachmentPair.ConnectedFrame = ConstraintFrame.CreateWorld(bodies["前车架"].gameObject, pivot, axis);
            // This is the opposite-side bucket/boom pin, coaxial with Hinge25.
            // The source incorrectly attaches it to the small linkage as well as
            // Hinge27, constraining that linkage at two distinct pivot positions.
            var bucketPin = constraints["Hinge23"];
            var bucketPinPosition = bucketPin.AttachmentPair.ReferenceFrame.Position;
            var bucketPinRotation = bucketPin.AttachmentPair.ReferenceFrame.Rotation;
            bucketPin.AttachmentPair.Synchronized = false;
            bucketPin.AttachmentPair.ConnectedFrame = ConstraintFrame.CreateWorld(
                bodies["动臂"].gameObject, bucketPinPosition, bucketPinRotation);
            var controller = root.GetComponent<LoaderPhysicsController>() ?? root.AddComponent<LoaderPhysicsController>();
            string[] wheelNames = { "左前轮", "右前轮", "左后轮", "右后轮" };
            string[] hingeNames = { "Hinge9", "Hinge31", "Hinge3", "Hinge29" };
            controller.WheelHinges = hingeNames.Select(n => constraints[n]).ToArray();
            controller.WheelRadii = new float[4];
            controller.WheelDirections = new float[] { -1, -1, -1, -1 };
            for (int i = 0; i < 4; ++i) {
                var body = bodies[wheelNames[i]];
                foreach (var shape in body.GetComponentsInChildren<Shape>()) {
                    shape.Material = i < 2 ? frontTire : rearTire;
                    if (shape is AGXUnity.Collide.Mesh)
                        shape.CollisionsEnabled = false;
                }
                var cylinder = body.GetComponentInChildren<AGXUnity.Collide.Cylinder>();
                if (cylinder == null) {
                    var tireCollision = new GameObject("Tire Contact Cylinder");
                    tireCollision.transform.SetParent(body.transform, false);
                    tireCollision.transform.localRotation = Quaternion.Euler(90, 0, 0);
                    cylinder = tireCollision.AddComponent<AGXUnity.Collide.Cylinder>();
                }
                cylinder.Radius = 0.178854f;
                cylinder.Height = 0.132033f;
                cylinder.EnableMassProperties = false;
                cylinder.Material = i < 2 ? frontTire : rearTire;
                var tire = body.GetComponent<OneBodyTire>() ?? body.gameObject.AddComponent<OneBodyTire>();
                if (!tire.SetRigidBody(body))
                    throw new InvalidOperationException("Unable to configure tire " + body.name);
                controller.WheelRadii[i] = tire.Radius;
                ConfigureMotor(controller.WheelHinges[i], 300, false);
            }
            controller.SteeringHinge = constraints["Hinge4"];
            ConfigureMotor(controller.SteeringHinge, 10000, true);
            ConfigureRange(controller.SteeringHinge, -25 * Mathf.Deg2Rad, 25 * Mathf.Deg2Rad);
            controller.LiftCylinders = new[] { constraints["Prismatic35"], constraints["Prismatic37"] };
            foreach (var cylinder in controller.LiftCylinders) {
                ConfigureMotor(cylinder, 15000, true);
                ConfigureRange(cylinder, -0.10f, 0.02f);
            }
            controller.TiltCylinder = constraints["Prismatic33"];
            ConfigureMotor(controller.TiltCylinder, 12000, true);
            ConfigureRange(controller.TiltCylinder, -0.04f, 0.04f);
            // Steering rods follow the central steering actuator. Driving or locking
            // them as well would overconstrain this closed hydraulic linkage.
            foreach (var name in new[] { "Prismatic39", "Prismatic41" }) {
                var c = constraints[name];
                c.GetController<TargetSpeedController>().Enable = false;
                c.GetController<LockController>().Enable = false;
                ConfigureRange(c, -0.08f, 0.08f);
            }
            controller.ContactMaterials = contacts;
            var bucket = bodies["铲斗"];
            foreach (var shape in bucket.GetComponentsInChildren<Shape>())
                shape.Material = bucketMaterial;
            var meshTransform = bucket.GetComponentInChildren<MeshFilter>().transform;
            var shovel = bucket.GetComponent<DeformableTerrainShovel>() ?? bucket.gameObject.AddComponent<DeformableTerrainShovel>();
            // Full-width shell rim and cutting lip, excluding the narrow mounting lugs.
            shovel.TopEdge = Edge(bucket.transform, meshTransform, -0.9157f, -0.14155f, 0.305f);
            shovel.CuttingEdge = Edge(bucket.transform, meshTransform, -1.0138875f, -0.4264398f, 0.32374f);
            shovel.Settings = settings;
            shovel.HasTeeth = false; // Imported bucket has a continuous cutting lip.
            if (!shovel.HasValidateEdges())
                throw new InvalidOperationException("Invalid shovel edges.");
            PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
        }
        finally {
            PrefabUtility.UnloadPrefabContents(root);
        }
        foreach (var contact in contacts)
            ContactMaterialManager.Instance.Add(contact);
        EditorUtility.SetDirty(ContactMaterialManager.Instance);
        AssetDatabase.SaveAssets();
        EditorSceneManager.MarkSceneDirty(SceneManager.GetActiveScene());
        EditorSceneManager.SaveScene(SceneManager.GetActiveScene());
        Debug.Log("Loader physics configured: four tire models, wheel motors, hydraulic locks and ranges, boom pin, terrain shovel and contact materials.");
    }

    private static void ConfigureMotor(Constraint c, float force, bool hold)
    {
        var motor = c.GetController<TargetSpeedController>();
        motor.Enable = !hold;
        motor.Speed = 0;
        motor.Compliance = 1e-8f;
        motor.Damping = 0.05f;
        motor.ForceRange = new RangeReal(-force, force);
        motor.LockAtZeroSpeed = false;
        var positionLock = c.GetController<LockController>();
        positionLock.Enable = hold;
        positionLock.Position = 0;
        positionLock.Compliance = 1e-8f;
        positionLock.Damping = 0.05f;
        positionLock.ForceRange = new RangeReal(-force, force);
    }

    private static void ConfigureRange(Constraint c, float min, float max)
    {
        var range = c.GetController<RangeController>();
        range.Enable = true;
        range.Range = new RangeReal(min, max);
        range.Compliance = 1e-8f;
        range.Damping = 0.05f;
    }

    private static Line Edge(Transform bucket, Transform mesh, float x, float z, float halfWidth)
    {
        return Line.Create(bucket.gameObject,
            bucket.InverseTransformPoint(mesh.TransformPoint(new Vector3(x, -halfWidth, z))),
            bucket.InverseTransformPoint(mesh.TransformPoint(new Vector3(x, halfWidth, z))));
    }

    private static T CopyAsset<T>(string path, string sourceName, string name) where T : UnityEngine.Object
    {
        var destination = PhysicsFolder + "/" + name + ".asset";
        var existing = AssetDatabase.LoadAssetAtPath<T>(destination);
        if (existing != null)
            return existing;
        var source = AssetDatabase.LoadAllAssetsAtPath(path).OfType<T>().First(x => x.name == sourceName);
        var clone = UnityEngine.Object.Instantiate(source);
        clone.name = name;
        AssetDatabase.CreateAsset(clone, destination);
        return clone;
    }

    private static ShapeMaterial GetGround(DeformableTerrain terrain)
    {
        var path = PhysicsFolder + "/LoaderGround.asset";
        var ground = AssetDatabase.LoadAssetAtPath<ShapeMaterial>(path);
        if (ground == null) {
            ground = terrain != null ? UnityEngine.Object.Instantiate(terrain.Material) : ScriptAsset.Create<ShapeMaterial>();
            ground.name = "LoaderGround";
            AssetDatabase.CreateAsset(ground, path);
        }
        return ground;
    }

    private static ContactMaterial Contact(ShapeMaterial wheel, ShapeMaterial ground, FrictionModel friction, float mu, float young)
    {
        var path = PhysicsFolder + "/" + wheel.name + "_" + ground.name + ".asset";
        var material = AssetDatabase.LoadAssetAtPath<ContactMaterial>(path);
        if (material == null) {
            material = ScriptAsset.Create<ContactMaterial>();
            AssetDatabase.CreateAsset(material, path);
        }
        material.Material1 = wheel;
        material.Material2 = ground;
        material.FrictionModel = friction;
        material.FrictionCoefficients = new Vector2(mu, mu);
        material.YoungsModulus = young;
        material.Restitution = 0;
        material.Damping = 0.15f;
        EditorUtility.SetDirty(material);
        return material;
    }

    [MenuItem("Tools/Loader Physics/Create Validation Scene")]
    public static void CreateValidationScene()
    {
        if (EditorApplication.isPlaying)
            throw new InvalidOperationException("Create validation scene in edit mode.");
        var previous = SceneManager.GetActiveScene();
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
        SceneManager.SetActiveScene(scene);
        var root = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath), scene);
        root.transform.SetPositionAndRotation(new Vector3(0, 0.45f, 0), Quaternion.Euler(-90, 0, 0));
        root.GetComponent<LoaderPhysicsController>().KeyboardInput = true;
        var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
        ground.name = "AGX Test Ground";
        ground.transform.position = new Vector3(0, -0.1f, 0);
        ground.transform.localScale = new Vector3(30, 0.2f, 30);
        UnityEngine.Object.DestroyImmediate(ground.GetComponent<Collider>());
        // Keep the AGX shape unscaled to avoid scaling both half extents and transform.
        var collision = new GameObject("Ground Collision");
        collision.transform.position = new Vector3(0, -0.1f, 0);
        var box = collision.AddComponent<AGXUnity.Collide.Box>();
        box.HalfExtents = new Vector3(15, 0.1f, 15);
        box.Material = AssetDatabase.LoadAssetAtPath<ShapeMaterial>(PhysicsFolder + "/LoaderGround.asset");
        var camera = new GameObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.transform.position = new Vector3(-2.2f, 1.5f, -2.5f);
        camera.transform.LookAt(new Vector3(-0.3f, 0.5f, 0));
        var light = new GameObject("Directional Light").AddComponent<Light>();
        light.type = LightType.Directional;
        light.transform.rotation = Quaternion.Euler(50, -30, 0);
        var sim = new GameObject("AGXUnity.Simulation").AddComponent<Simulation>();
        sim.TimeStep = 0.01f;
        sim.AutoSteppingMode = Simulation.AutoSteppingModes.FixedUpdate;
        EditorSceneManager.SaveScene(scene, TestScene);
        EditorSceneManager.CloseScene(scene, true);
        SceneManager.SetActiveScene(previous);
    }
}
#endif
