using System;
using System.IO;
using System.Linq;
using AGXUnity.Model;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace TruckControl.Editor
{
    public static class TruckControlSetup
    {
        public const string RootPath = "Assets/control/truck";

        [MenuItem("Tools/Truck Control/Configure Excavator Scene")]
        public static void Configure()
        {
            if (Application.isPlaying) throw new InvalidOperationException("Stop Play Mode before configuration.");
            var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
            if (scene.path != "Assets/Scenes/Excavator.unity")
                throw new InvalidOperationException("Open Assets/Scenes/Excavator.unity first.");
            Directory.CreateDirectory(RootPath + "/Validation");
            if (!File.Exists(RootPath + "/Validation/Excavator_before_control.unity"))
                EditorSceneManager.SaveScene(scene, RootPath + "/Validation/Excavator_before_control.unity", true);
            RepairSceneAssets();
            var trucks = UnityEngine.Object.FindObjectsOfType<TruckPhysicsController>().OrderBy(t => t.transform.position.x).ToArray();
            if (trucks.Length != 2) throw new InvalidOperationException("Expected exactly two trucks.");
            var root = GameObject.Find("Truck Autonomous Control") ?? new GameObject("Truck Autonomous Control");
            var bridge = root.GetComponent<TruckUnityBridge>() ?? root.AddComponent<TruckUnityBridge>();
            bridge.Vehicles = trucks.Select((truck, index) => {
                var adapter = truck.GetComponent<TruckVehicleAdapter>() ?? truck.gameObject.AddComponent<TruckVehicleAdapter>();
                adapter.VehicleId = "truck_" + (index + 1);
                adapter.Physics = truck;
                var tires = truck.GetComponentsInChildren<TwoBodyTire>();
                var rear = tires.Where(t => t.name.StartsWith("后轮")).Select(t => t.RimRigidBody.transform.position).ToArray();
                var front = tires.Where(t => t.name.StartsWith("前轮")).Select(t => t.RimRigidBody.transform.position).ToArray();
                Vector3 rearPoint = (rear[0] + rear[1]) * 0.5f;
                Vector3 frontPoint = (front[0] + front[1]) * 0.5f;
                var axle = truck.Chassis.transform.Find("TruckRearAxle");
                if (axle == null) { axle = new GameObject("TruckRearAxle").transform; axle.SetParent(truck.Chassis.transform); }
                axle.SetPositionAndRotation(rearPoint, Quaternion.LookRotation((frontPoint - rearPoint).normalized, Vector3.up));
                adapter.RearAxle = axle;
                AddStation(root.transform, adapter.VehicleId + "/load", rearPoint, axle.forward);
                AddStation(root.transform, adapter.VehicleId + "/load_approach", rearPoint + axle.forward * 5.5f, axle.forward);
                return adapter;
            }).ToArray();
            AddStation(root.transform, "dump", new Vector3(1.48f, 0.1494f, -15.25f), Vector3.forward);
            AddStation(root.transform, "dump_approach", new Vector3(1.48f, 0.1494f, -12.75f), Vector3.forward);
            AddStation(root.transform, "dump_exit", new Vector3(1.48f, 0.1494f, -12.1f), Vector3.forward);
            AddStation(root.transform, "dump_wait", new Vector3(3.70f, 0.1494f, -11.8f), Vector3.back);
            bridge.Stations = root.GetComponentsInChildren<TruckStation>();
            bridge.Equipment = new[] { GameObject.Find("loader"), GameObject.Find("卡特365_v3") };
            bridge.ManualStepping = false;
            bridge.ValidationFixtureEnabled = true;
            ConfigureDryValidationMaterial();
            foreach (var truck in trucks) { truck.KeyboardInput = false; truck.Brake = true; }
            EditorSceneManager.MarkSceneDirty(scene);
            EditorSceneManager.SaveScene(scene);
            AssetDatabase.Refresh();
            Debug.Log("Dry loose material demo configured. Press Play to use Auto Start Demo, or connect your own ROS 2 gateway first.");
        }

        public static void RepairSceneAssets()
        {
            Directory.CreateDirectory(RootPath + "/Validation");
            var ramp = GameObject.Find("AccessRamp");
            if (ramp != null) {
                var shape = ramp.GetComponent<AGXUnity.Collide.Mesh>();
                if (shape != null && shape.SourceObjects.Any(m => m == null)) {
                    // The original procedural asset was removed. Rebuild a closed wedge
                    // joining the existing platform's front edge to the floor.
                    var platform = GameObject.Find("ExcavatorPlatform").GetComponent<AGXUnity.Collide.Box>();
                    var p = platform.transform.position;
                    float x0=p.x-platform.HalfExtents.x, x1=p.x+platform.HalfExtents.x;
                    float edge=p.z-platform.HalfExtents.z, toe=edge-1.8f, top=p.y+platform.HalfExtents.y;
                    string path=RootPath+"/Validation/AccessRamp.asset";
                    var mesh=AssetDatabase.LoadAssetAtPath<UnityEngine.Mesh>(path);
                    if (mesh == null) {
                        mesh=new UnityEngine.Mesh { name="TruckControl Access Ramp" };
                        mesh.vertices=new[]{new Vector3(x0,0,toe),new Vector3(x1,0,toe),
                            new Vector3(x0,0,edge),new Vector3(x1,0,edge),new Vector3(x0,top,edge),new Vector3(x1,top,edge)};
                        mesh.triangles=new[]{0,4,1,1,4,5,0,2,4,1,5,3,2,3,5,2,5,4,0,1,3,0,3,2};
                        mesh.RecalculateNormals(); mesh.RecalculateBounds();
                        AssetDatabase.CreateAsset(mesh,path);
                    }
                    shape.SetSourceObject(mesh);
                    var filter=ramp.GetComponentInChildren<MeshFilter>();
                    if (filter != null) filter.sharedMesh=mesh;
                }
            }
            string prefabPath=RootPath+"/Validation/TruckSoilParticle.prefab";
            var prefab=AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (prefab == null) {
                var sphere=GameObject.CreatePrimitive(PrimitiveType.Sphere);
                sphere.name="Truck Soil Particle";
                UnityEngine.Object.DestroyImmediate(sphere.GetComponent<Collider>());
                var material=new Material(sphere.GetComponent<MeshRenderer>().sharedMaterial);
                material.color=new Color(.37f,.24f,.12f); material.enableInstancing=true;
                AssetDatabase.CreateAsset(material,RootPath+"/Validation/Truck Soil Particle.mat");
                sphere.GetComponent<MeshRenderer>().sharedMaterial=material;
                prefab=PrefabUtility.SaveAsPrefabAsset(sphere,prefabPath);
                UnityEngine.Object.DestroyImmediate(sphere);
            }
            foreach(var renderer in UnityEngine.Object.FindObjectsOfType<AGXUnity.Rendering.DeformableTerrainParticleRenderer>())
                if(renderer.GranuleInstance == null) renderer.GranuleInstance=prefab;
            AssetDatabase.SaveAssets();
        }

        static void AddStation(Transform root, string id, Vector3 position, Vector3 forward)
        {
            string name = id.Replace('/', '_');
            var marker = root.Find(name);
            if (marker == null) { marker = new GameObject(name).transform; marker.SetParent(root); }
            marker.SetPositionAndRotation(position, Quaternion.LookRotation(forward, Vector3.up));
            var station = marker.GetComponent<TruckStation>() ?? marker.gameObject.AddComponent<TruckStation>();
            station.StationId = id;
        }

        [MenuItem("Tools/Truck Control/Create Lockstep Validation Scene")]
        public static void CreateValidationScene()
        {
            Configure();
            var bridge = UnityEngine.Object.FindObjectOfType<TruckUnityBridge>();
            bridge.ManualStepping = true;
            bridge.ValidationFixtureEnabled = true;
            ConfigureDryValidationMaterial();
            bridge.StepsPerCommand = 5;
            Time.fixedDeltaTime = 0.01f;
            AGXUnity.Simulation.Instance.TimeStep = 0.01f;
            var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
            EditorSceneManager.SaveScene(scene, RootPath + "/Validation/TruckCooperationValidation.unity");
            AssetDatabase.Refresh();
        }

        public static void ConfigureDryValidationMaterial()
        {
            string path=RootPath+"/Validation/Dry Loose Soil.asset";
            var material=AssetDatabase.LoadAssetAtPath<AGXUnity.Model.DeformableTerrainMaterial>(path);
            if(material == null){
                var source=UnityEngine.Object.FindObjectOfType<TruckPhysicsController>().CargoTerrain.DefaultTerrainMaterial;
                material=UnityEngine.Object.Instantiate(source);
                material.name="Dry Loose Soil";
                material.Cohesion=0;
                material.ParticleCohesion=0;
                material.ParticleTerrainCohesion=0;
                AssetDatabase.CreateAsset(material,path);
            }
            foreach(var truck in UnityEngine.Object.FindObjectsOfType<TruckPhysicsController>()){
                truck.CargoTerrain.DefaultTerrainMaterial=material;
                EditorUtility.SetDirty(truck.CargoTerrain);
                PrefabUtility.RecordPrefabInstancePropertyModifications(truck.CargoTerrain);
            }
            var bridge=UnityEngine.Object.FindObjectOfType<TruckUnityBridge>();
            if(bridge != null){
                bridge.MaterialProfile="dry_loose_zero_cohesion";
                var panel=bridge.GetComponent<TruckOperatorPanel>() ?? bridge.gameObject.AddComponent<TruckOperatorPanel>();
                panel.UseOperatorHandshakes=false;
            }
            AssetDatabase.SaveAssets();
            EditorSceneManager.MarkSceneDirty(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
        }

        [MenuItem("Tools/Truck Control/Use Dry Loose Soil In Current Scene")]
        public static void UseDryLooseSoilInCurrentScene()
        {
            if(Application.isPlaying)throw new InvalidOperationException("Stop Play Mode first.");
            ConfigureDryValidationMaterial();
            UnityEngine.Object.FindObjectOfType<TruckOperatorPanel>().UseOperatorHandshakes=true;
            EditorSceneManager.MarkSceneDirty(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
            EditorSceneManager.SaveScene(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
        }
    }
}
