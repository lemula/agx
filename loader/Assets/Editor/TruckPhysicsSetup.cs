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
using Body = AGXUnity.RigidBody;
using Shape = AGXUnity.Collide.Shape;

public static class TruckPhysicsSetup
{
    public const string PrefabPath = "Assets/import/truck/truck.prefab";
    public const string Folder = "Assets/import/truck/Physics";
    public const string ValidationScene = Folder + "/TruckPhysicsValidation.unity";

    [MenuItem("Tools/Truck Physics/Configure Imported Truck")]
    public static void Configure()
    {
        if (EditorApplication.isPlaying) throw new InvalidOperationException("Configure in edit mode.");
        Directory.CreateDirectory("TruckPhysicsBackups");
        if (!File.Exists("TruckPhysicsBackups/truck.prefab.original")) File.Copy(PrefabPath, "TruckPhysicsBackups/truck.prefab.original");
        var scene = SceneManager.GetActiveScene();
        if (!string.IsNullOrEmpty(scene.path)) {
            if (!File.Exists("TruckPhysicsBackups/scene.unity.original")) File.Copy(scene.path, "TruckPhysicsBackups/scene.unity.original");
            EditorSceneManager.SaveScene(scene);
            File.Copy(scene.path, "TruckPhysicsBackups/working_scene.unity", true);
        }
        var reference = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/import/AGX_truck/BedTruck.prefab");
        float referenceMass = reference.GetComponentsInChildren<Body>().Sum(b => b.MassProperties.Mass.Value);
        var referenceBed = reference.GetComponentsInChildren<Body>().First(b => b.name == "Bed");
        var referenceChassis = reference.GetComponentsInChildren<Body>().First(b => b.name == "Truck_Body");
        var tireMaterial = Clone<ShapeMaterial>("Assets/import/AGX_truck/Physics/BedTruck Tire SM.asset", "Truck Tire");
        var properties = Clone<TwoBodyTireProperties>("Assets/import/AGX_truck/Physics/BedTruck Tire Properties.asset", "Truck Tire Properties");
        var sourceProperties = AssetDatabase.LoadAssetAtPath<TwoBodyTireProperties>("Assets/import/AGX_truck/Physics/BedTruck Tire Properties.asset");
        var terrain = UnityEngine.Object.FindObjectOfType<DeformableTerrain>();
        var ground = AssetDatabase.LoadAssetAtPath<ShapeMaterial>(Folder + "/Truck Ground.asset");
        if (ground == null) {
            ground = terrain != null && terrain.Material != null ? UnityEngine.Object.Instantiate(terrain.Material) : ScriptAsset.Create<ShapeMaterial>();
            ground.name = "Truck Ground"; AssetDatabase.CreateAsset(ground, Folder + "/Truck Ground.asset");
        }
        var friction = AssetDatabase.LoadAssetAtPath<FrictionModel>(Folder + "/Truck Friction.asset");
        if (friction == null) { friction = ScriptAsset.Create<FrictionModel>(); AssetDatabase.CreateAsset(friction, Folder + "/Truck Friction.asset"); }
        friction.Type = FrictionModel.EType.IterativeProjectedFriction;
        friction.SolveType = FrictionModel.ESolveType.Split;
        var surfaces = new[] { ground, terrain != null ? terrain.Material : null, terrain != null ? terrain.ParticleMaterial : null }.Where(x => x != null).Distinct().ToArray();
        var contacts = surfaces.Select(s => Contact(tireMaterial, s, friction)).ToArray();
        var root = PrefabUtility.LoadPrefabContents(PrefabPath);
        try {
            var bodies = root.GetComponentsInChildren<Body>().ToDictionary(b => b.name);
            var joints = root.GetComponentsInChildren<Constraint>().ToDictionary(c => c.name);
            var chassis = bodies["卡车架"]; var bed = bodies["翻斗"];
            // The source chassis contains a trim part's 0.162 kg mass. Use the
            // reference chassis/bed mass ratio at the target bed's imported mass.
            float chassisMass = referenceChassis.MassProperties.Mass.Value * bed.MassProperties.Mass.Value / referenceBed.MassProperties.Mass.Value;
            SetMass(chassis, chassisMass);
            var frameCenter = root.transform.TransformPoint(new Vector3(-0.30f, 0, 0.22f));
            chassis.MassProperties.CenterOfMassOffset.UseDefault = false;
            chassis.MassProperties.CenterOfMassOffset.UserValue = chassis.transform.InverseTransformPoint(frameCenter);
            var localPoints = chassis.GetComponentsInChildren<MeshFilter>().SelectMany(mf => mf.sharedMesh.vertices.Select(v => chassis.transform.InverseTransformPoint(mf.transform.TransformPoint(v)))).ToArray();
            var bb = new Bounds(localPoints[0], Vector3.zero); foreach (var p in localPoints) bb.Encapsulate(p);
            var s = bb.size;
            chassis.MassProperties.InertiaDiagonal.UseDefault = false;
            chassis.MassProperties.InertiaDiagonal.UserValue = chassisMass / 12f * new Vector3(s.y*s.y+s.z*s.z, s.x*s.x+s.z*s.z, s.x*s.x+s.y*s.y);
            chassis.MassProperties.InertiaOffDiagonal.UseDefault = false;
            chassis.MassProperties.InertiaOffDiagonal.UserValue = Vector3.zero;

            foreach (var c in joints.Values) { c.SetCompliance(1e-8f); c.SetDamping(0.05f); c.CollisionsState = Constraint.ECollisionsState.DisableRigidBody1VsRigidBody2; }
            var commonTipAxis = joints["Hinge15"].AttachmentPair.ReferenceFrame.Rotation * Vector3.forward;
            // Both upper cylinder pins belong to the bed; Hinge13 was attached to the chassis.
            foreach (var name in new[] { "Hinge12", "Hinge13", "Hinge14", "Hinge15" }) {
                var c = joints[name]; var p = c.AttachmentPair.ReferenceFrame.Position;
                var connected = name == "Hinge13" || name == "Hinge15" ? bed.gameObject : chassis.gameObject;
                Frames(c, c.AttachmentPair.ReferenceObject, connected, p, commonTipAxis);
            }
            // Concentric 15.22 mm rear chassis pivot bore, fitted from the source mesh.
            var pivot = root.transform.TransformPoint(new Vector3(0.076792f, -0.00043f, 0.276776f));
            Constraint bedHinge;
            if (!joints.TryGetValue("TruckBedHinge", out bedHinge)) {
                bedHinge = Constraint.Create(ConstraintType.Hinge,
                    ConstraintFrame.CreateWorld(bed.gameObject, pivot, commonTipAxis),
                    ConstraintFrame.CreateWorld(chassis.gameObject, pivot, commonTipAxis));
                if (bedHinge == null) throw new InvalidOperationException("Unable to create bed pivot.");
                bedHinge.name = "TruckBedHinge"; bedHinge.transform.SetParent(root.transform, false);
            }
            Frames(bedHinge, bed.gameObject, chassis.gameObject, pivot, commonTipAxis);
            bedHinge.SetCompliance(1e-8f); bedHinge.SetDamping(0.05f);
            bedHinge.CollisionsState = Constraint.ECollisionsState.DisableRigidBody1VsRigidBody2;
            Limit(bedHinge, 0, 55 * Mathf.Deg2Rad);
            var controller = root.GetComponent<TruckPhysicsController>() ?? root.AddComponent<TruckPhysicsController>();
            controller.Chassis = chassis; controller.BedHinge = bedHinge;
            controller.ContactMaterials = contacts;
            controller.WheelHinges = new[] { joints["Hinge8"], joints["Hinge10"], joints["Hinge4"], joints["Hinge2"] };
            controller.SteeringHinges = new[] { joints["Hinge6"], joints["Hinge5"] };
            string[] wheelNames = { "前轮", "前轮 (1)", "后轮", "后轮 (1)" };
            var lateral = root.transform.TransformDirection(Vector3.up);
            float radius = 0.149384f;
            for (int i = 0; i < 4; ++i) {
                var tireBody = bodies[wheelNames[i]];
                var rimName = "Truck Rim " + i;
                var rim = root.GetComponentsInChildren<Body>().FirstOrDefault(b => b.name == rimName);
                bool newRim = rim == null;
                if (newRim) {
                    var go = new GameObject(rimName); go.transform.SetParent(root.transform, false);
                    go.transform.SetPositionAndRotation(tireBody.transform.position, tireBody.transform.rotation);
                    rim = go.AddComponent<Body>(); rim.MassProperties.CopyFrom(tireBody.MassProperties);
                    float fraction = i < 2 ? 1f/6f : 1f/11f;
                    float mass = tireBody.MassProperties.Mass.Value;
                    var diagonal = tireBody.MassProperties.InertiaDiagonal.Value;
                    var off = tireBody.MassProperties.InertiaOffDiagonal.Value;
                    SetMass(rim, mass * fraction); SetMass(tireBody, mass * (1-fraction));
                    rim.MassProperties.InertiaDiagonal.UseDefault = false; rim.MassProperties.InertiaDiagonal.UserValue = diagonal * fraction;
                    tireBody.MassProperties.InertiaDiagonal.UseDefault = false; tireBody.MassProperties.InertiaDiagonal.UserValue = diagonal * (1-fraction);
                    rim.MassProperties.InertiaOffDiagonal.UseDefault = false; rim.MassProperties.InertiaOffDiagonal.UserValue = off * fraction;
                    tireBody.MassProperties.InertiaOffDiagonal.UseDefault = false; tireBody.MassProperties.InertiaOffDiagonal.UserValue = off * (1-fraction);
                }
                var hinge = controller.WheelHinges[i]; var pin = hinge.AttachmentPair.ReferenceFrame.Position;
                Frames(hinge, rim.gameObject, hinge.AttachmentPair.ConnectedObject, pin, lateral);
                Motor(hinge, 350, false); hinge.GetController<TargetSpeedController>().Enable = false;
                foreach (var shape in tireBody.GetComponentsInChildren<Shape>()) {
                    shape.Material = tireMaterial;
                    if (shape is AGXUnity.Collide.Mesh) shape.CollisionsEnabled = false;
                }
                var cylinder = tireBody.GetComponentInChildren<AGXUnity.Collide.Cylinder>();
                if (cylinder == null) { var go = new GameObject("Truck Tire Contact"); go.transform.SetParent(tireBody.transform, false); cylinder = go.AddComponent<AGXUnity.Collide.Cylinder>(); }
                cylinder.transform.rotation = Quaternion.FromToRotation(Vector3.up, lateral);
                cylinder.Radius = radius; cylinder.Height = i < 2 ? 0.064f : 0.18f;
                cylinder.Material = tireMaterial; cylinder.EnableMassProperties = false;
                var model = tireBody.GetComponent<TwoBodyTire>() ?? tireBody.gameObject.AddComponent<TwoBodyTire>();
                model.TireRigidBody = tireBody; model.RimRigidBody = rim;
                model.TireRadius = radius; model.RimRadius = radius * (0.3200003f / 0.5174882f);
                model.Properties = properties;
            }
            float emptyMass = root.GetComponentsInChildren<Body>().Sum(b => b.MassProperties.Mass.Value);
            float massPerWheelRatio = (emptyMass / 4) / (referenceMass / 6);
            float lengthRatio = radius / 0.5174882f;
            float k = massPerWheelRatio / lengthRatio;
            float damping = Mathf.Sqrt(k * massPerWheelRatio);
            properties.RadialStiffness = sourceProperties.RadialStiffness * k;
            properties.LateralStiffness = sourceProperties.LateralStiffness * k;
            properties.RadialDampingCoefficient = sourceProperties.RadialDampingCoefficient * damping;
            properties.LateralDampingCoefficient = sourceProperties.LateralDampingCoefficient * damping;
            float kr = massPerWheelRatio * lengthRatio;
            float cr = Mathf.Sqrt(kr * massPerWheelRatio * lengthRatio * lengthRatio);
            properties.BendingStiffness = sourceProperties.BendingStiffness * kr;
            properties.TorsionalStiffness = sourceProperties.TorsionalStiffness * kr;
            properties.BendingDampingCoefficient = sourceProperties.BendingDampingCoefficient * cr;
            properties.TorsionalDampingCoefficient = sourceProperties.TorsionalDampingCoefficient * cr;
            EditorUtility.SetDirty(properties);
            controller.TireRadius = radius;
            controller.MaxEngineTorque = Mathf.Max(10, 1000 * (emptyMass / referenceMass) * lengthRatio);
            controller.EngineDirection = 1;
            controller.ShaftInertia = Mathf.Max(0.001f, (emptyMass / referenceMass) * lengthRatio * lengthRatio);
            controller.WheelBase = Vector3.Distance(bodies["前轮"].transform.position, bodies["后轮"].transform.position);
            // Use axle separation along the chassis, excluding the lateral offset of dual rear wheels.
            controller.WheelBase = 0.5082f; controller.FrontTrack = 0.5098f;
            foreach (var c in controller.SteeringHinges) { Motor(c, 1500, true); Limit(c, -35*Mathf.Deg2Rad, 35*Mathf.Deg2Rad); }
            controller.TipCylinders = new[] { joints["Prismatic17"], joints["Prismatic19"] };
            foreach (var c in controller.TipCylinders) { Motor(c, 15000, true); Limit(c, -0.20f, 0.005f); }
            SetupCargo(root, bed, controller, terrain, ground);
            controller.CargoTerrain.TerrainMesh.sharedMesh = null;
            PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
        }
        finally { PrefabUtility.UnloadPrefabContents(root); }
        foreach (var contact in contacts) ContactMaterialManager.Instance.Add(contact);
        EditorUtility.SetDirty(ContactMaterialManager.Instance);
        AssetDatabase.SaveAssets();
        EditorSceneManager.MarkSceneDirty(scene); EditorSceneManager.SaveScene(scene);
        Debug.Log("Truck physics configured and saved.");
    }

    private static void SetupCargo(GameObject root, Body bed, TruckPhysicsController controller, DeformableTerrain groundTerrain, ShapeMaterial groundMaterial)
    {
        var go = bed.transform.Find("Truck Cargo Terrain");
        if (go == null) { go = new GameObject("Truck Cargo Terrain").transform; go.SetParent(bed.transform, false); }
        var up = root.transform.TransformDirection(new Vector3(-0.0628f,0,0.998026f));
        var forward = root.transform.TransformDirection(new Vector3(0,-1,0));
        go.SetPositionAndRotation(root.transform.TransformPoint(new Vector3(-0.01f,-0.00043f,0.337f)), Quaternion.LookRotation(forward,up));
        var cargo = go.GetComponent<MovableTerrain>() ?? go.gameObject.AddComponent<MovableTerrain>();
        cargo.SizeCells = new Vector2Int(16,13); cargo.ElementSize = 0.04f;
        cargo.MaximumDepth = 0; cargo.InvertDepthDirection = false;
        cargo.Material = groundTerrain != null && groundTerrain.Material != null ? groundTerrain.Material : groundMaterial;
        cargo.ParticleMaterial = groundTerrain != null ? groundTerrain.ParticleMaterial : null;
        cargo.DefaultTerrainMaterial = groundTerrain != null ? groundTerrain.DefaultTerrainMaterial : null;
        var visual = AssetDatabase.LoadAssetAtPath<Material>("Assets/import/AGX_truck/Visual Materials/BedMaterial.mat");
        cargo.TerrainRenderer.sharedMaterial = visual;
        cargo.TerrainRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        var failure = bed.transform.Find("Truck Dump Failure Volume");
        if (failure == null) { failure = new GameObject("Truck Dump Failure Volume").transform; failure.SetParent(bed.transform,false); }
        failure.gameObject.SetActive(false);
        failure.SetPositionAndRotation(go.position + go.up*0.12f, go.rotation);
        var box = failure.GetComponent<AGXUnity.Collide.Box>() ?? failure.gameObject.AddComponent<AGXUnity.Collide.Box>();
        box.HalfExtents = new Vector3(0.40f,0.16f,0.29f); box.IsSensor = true;
        box.CollisionsEnabled = false; box.EnableMassProperties = false;
        var volume = failure.GetComponent<DeformableTerrainFailureVolume>() ?? failure.gameObject.AddComponent<DeformableTerrainFailureVolume>();
        volume.enabled = false; failure.gameObject.SetActive(true);
        controller.CargoTerrain = cargo; controller.DumpFailureVolume = volume;
    }
    private static void Frames(Constraint c, GameObject a, GameObject b, Vector3 point, Vector3 axis)
    {
        c.AttachmentPair.Synchronized = false;
        c.AttachmentPair.ReferenceFrame = ConstraintFrame.CreateWorld(a,point,axis);
        c.AttachmentPair.ConnectedFrame = ConstraintFrame.CreateWorld(b,point,axis);
    }
    private static void Motor(Constraint c, float force, bool hold)
    {
        var m=c.GetController<TargetSpeedController>(); m.Enable=!hold; m.Speed=0; m.Compliance=1e-8f; m.Damping=0.05f; m.ForceRange=new RangeReal(-force,force);
        var l=c.GetController<LockController>(); l.Enable=hold; l.Position=0; l.Compliance=1e-8f; l.Damping=0.05f; l.ForceRange=new RangeReal(-force,force);
    }
    private static void Limit(Constraint c,float min,float max)
    {
        var r=c.GetController<RangeController>(); r.Enable=true; r.Range=new RangeReal(min,max); r.Compliance=1e-8f; r.Damping=0.05f;
    }
    private static void SetMass(Body b,float m) { b.MassProperties.Mass.UseDefault=false; b.MassProperties.Mass.UserValue=m; }
    private static T Clone<T>(string path,string name) where T:UnityEngine.Object
    {
        string dest=Folder+"/"+name+".asset"; var existing=AssetDatabase.LoadAssetAtPath<T>(dest); if(existing!=null)return existing;
        var source=AssetDatabase.LoadAssetAtPath<T>(path); if(source==null)throw new InvalidOperationException("Missing reference asset "+path);
        var result=UnityEngine.Object.Instantiate(source); result.name=name; AssetDatabase.CreateAsset(result,dest); return result;
    }
    private static ContactMaterial Contact(ShapeMaterial tire,ShapeMaterial ground,FrictionModel friction)
    {
        string path=Folder+"/Truck Tire_"+ground.name+".asset";
        var m=AssetDatabase.LoadAssetAtPath<ContactMaterial>(path); if(m==null){m=ScriptAsset.Create<ContactMaterial>();AssetDatabase.CreateAsset(m,path);}
        m.Material1=tire;m.Material2=ground;m.FrictionModel=friction;m.FrictionCoefficients=new Vector2(1,1);m.Restitution=0;m.Damping=0.15f;m.YoungsModulus=4e8f;EditorUtility.SetDirty(m);return m;
    }

    [MenuItem("Tools/Truck Physics/Create Validation Scene")]
    public static void CreateValidationScene()
    {
        if(EditorApplication.isPlaying)throw new InvalidOperationException("Create scene in edit mode.");
        var previous=SceneManager.GetActiveScene();var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Additive);SceneManager.SetActiveScene(scene);
        var root=(GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath),scene);
        root.transform.SetPositionAndRotation(new Vector3(0,0.025f,0),Quaternion.Euler(-90,0,0));
        var ground=GameObject.CreatePrimitive(PrimitiveType.Cube);ground.name="Truck Test Ground";ground.transform.position=new Vector3(0,-0.05f,0);ground.transform.localScale=new Vector3(20,0.1f,20);UnityEngine.Object.DestroyImmediate(ground.GetComponent<Collider>());
        var collision=new GameObject("AGX Ground");collision.transform.position=ground.transform.position;var box=collision.AddComponent<AGXUnity.Collide.Box>();box.HalfExtents=new Vector3(10,0.05f,10);box.Material=AssetDatabase.LoadAssetAtPath<ShapeMaterial>(Folder+"/Truck Ground.asset");
        var camera=new GameObject("Main Camera").AddComponent<Camera>();camera.tag="MainCamera";camera.transform.position=new Vector3(-1.7f,1.2f,-1.7f);camera.transform.LookAt(new Vector3(-0.15f,0.30f,0));
        var light=new GameObject("Directional Light").AddComponent<Light>();light.type=LightType.Directional;light.transform.rotation=Quaternion.Euler(50,-30,0);
        var simulation=new GameObject("AGXUnity.Simulation").AddComponent<Simulation>();simulation.TimeStep=0.01f;simulation.AutoSteppingMode=Simulation.AutoSteppingModes.FixedUpdate;
        EditorSceneManager.SaveScene(scene,ValidationScene);EditorSceneManager.CloseScene(scene,true);SceneManager.SetActiveScene(previous);
    }
}
#endif
