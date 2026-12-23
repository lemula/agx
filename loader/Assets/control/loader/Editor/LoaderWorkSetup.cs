using System;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Collide;
using AGXUnity.Model;
using AGXUnity.Rendering;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Body = AGXUnity.RigidBody;
using Object = UnityEngine.Object;

namespace LoaderWork.Editor
{
    public static class LoaderWorkSetup
    {
        public const string Folder = "Assets/control/loader/Validation";
        public const string ScenePath = Folder + "/LoaderWorkValidation.unity";

        [MenuItem("Tools/Loader Work/Build AGX Validation Scene")]
        public static void Build()
        {
            if (EditorApplication.isPlaying) throw new InvalidOperationException("Stop Play before building the yard.");
            if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)
                throw new InvalidOperationException("Save the current scene first.");
            Directory.CreateDirectory(Folder);
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var yard = new GameObject("Loader Work Yard").AddComponent<LoaderYard>();
            var mission = yard.gameObject.AddComponent<LoaderMission>();
            mission.Yard = yard;
            yard.gameObject.AddComponent<LoaderRosEndpoint>().Mission = mission;
            var simulation = Simulation.Instance;
            simulation.TimeStep = .01f;

            var terrainData = Asset("Yard Terrain", () => new TerrainData());
            terrainData.heightmapResolution = 257;
            terrainData.size = new Vector3(12.8f, 1.3f, 12.8f);
            var heights = new float[257, 257];
            for (int z = 0; z < 257; z++)
                for (int x = 0; x < 257; x++)
                {
                    float worldX = -6.4f + .05f * x;
                    float worldZ = -6.4f + .05f * z;
                    float boundary = Mathf.Min(yard.PileHalfWidth - Mathf.Abs(worldX - yard.PileCenterX),
                        worldZ - yard.PileToe, yard.PileBack - worldZ);
                    heights[z, x] = Mathf.Clamp(boundary * .72f, 0, .32f) / terrainData.size.y;
                }
            terrainData.SetHeights(0, 0, heights);
            EditorUtility.SetDirty(terrainData);
            var terrainObject = Terrain.CreateTerrainGameObject(terrainData);
            terrainObject.name = "Dry Material and Yard";
            terrainObject.transform.position = new Vector3(-6.4f, 0, -6.4f);
            Object.DestroyImmediate(terrainObject.GetComponent<TerrainCollider>());
            yard.Terrain = terrainObject.AddComponent<DeformableTerrain>();
            yard.Terrain.MaximumDepth = .18f;
            yard.Terrain.Material = Asset("Work Surface", () => ScriptAsset.Create<ShapeMaterial>());
            yard.Terrain.ParticleMaterial = Asset("Work Grains", () => ScriptAsset.Create<ShapeMaterial>());
            var dry = Asset("Loose Dry Material", () => ScriptAsset.Create<DeformableTerrainMaterial>());
            dry.SetPresetNameAndUpdateValues("dirt_1");
            dry.Cohesion = dry.ParticleCohesion = dry.ParticleTerrainCohesion = 0;
            EditorUtility.SetDirty(dry);
            yard.Terrain.DefaultTerrainMaterial = dry;

            var nativePrefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/import/loader/loader.prefab");
            var machine = (GameObject)PrefabUtility.InstantiatePrefab(nativePrefab);
            machine.transform.rotation = Quaternion.Euler(0, 90, 0) * Quaternion.Euler(-90, 0, 0);
            machine.transform.position = new Vector3(yard.PileCenterX, .435f, .3937f);
            var oldController = machine.GetComponent<LoaderPhysicsController>();
            if (oldController != null) oldController.enabled = false;
            var groups = machine.GetComponent<CollisionGroups>() ?? machine.AddComponent<CollisionGroups>();
            groups.AddGroup("LoaderWorkMachine", true);
            CollisionGroupsManager.Instance.SetEnablePair("LoaderWorkMachine", "LoaderWorkMachine", false);
            var vehicle = machine.AddComponent<LoaderActuation>();
            yard.Vehicle = vehicle;
            var bodies = machine.GetComponentsInChildren<Body>().ToDictionary(body => body.name);
            var joints = machine.GetComponentsInChildren<Constraint>().ToDictionary(joint => joint.name);
            vehicle.RearBody = bodies["后车架"];
            vehicle.FrontBody = bodies["前车架"];
            vehicle.Steering = joints["Hinge4"];
            vehicle.LiftLeft = joints["Prismatic35"];
            vehicle.LiftRight = joints["Prismatic37"];
            vehicle.Curl = joints["Prismatic33"];
            vehicle.Wheels = new[] { joints["Hinge9"], joints["Hinge31"], joints["Hinge3"], joints["Hinge29"] };
            vehicle.Shovel = machine.GetComponentInChildren<DeformableTerrainShovel>();
            Vector3 rear = (bodies["左后轮"].transform.position + bodies["右后轮"].transform.position) * .5f;
            Vector3 front = (bodies["左前轮"].transform.position + bodies["右前轮"].transform.position) * .5f;
            vehicle.RearAxle = Marker(vehicle.RearBody.transform, "Actual Rear Axle", rear);
            vehicle.FrontAxle = Marker(vehicle.FrontBody.transform, "Actual Front Axle", front);
            Vector3 pin = vehicle.Steering.AttachmentPair.ReferenceFrame.Position;
            vehicle.RearLength = Vector3.Dot(pin - rear, Vector3.forward);
            vehicle.FrontLength = Vector3.Dot(front - pin, Vector3.forward);

            yard.Bin = Marker(yard.transform, "Receiving Bin", new Vector3(1.05f, .065f, 3.79f));
            var boxMaterial = Asset("Bin Walls", () => ScriptAsset.Create<ShapeMaterial>());
            var paint = Paint("Receiving Bin Paint", new Color(.09f, .33f, .43f));
            Vector3 size = yard.BinInterior;
            float wall = .065f;
            yard.Obstacles = new[]
            {
                Box(yard.Bin, "Bin Floor", new Vector3(0,-wall*.5f,0), new Vector3(size.x+2*wall, wall, size.z+2*wall), boxMaterial, paint),
                Box(yard.Bin, "Bin Front Lip", new Vector3(0,size.y*.5f,-(size.z+wall)*.5f), new Vector3(size.x+2*wall,size.y,wall),boxMaterial,paint),
                Box(yard.Bin, "Bin Back Wall", new Vector3(0,size.y*.5f,(size.z+wall)*.5f), new Vector3(size.x+2*wall,size.y,wall),boxMaterial,paint),
                Box(yard.Bin, "Bin Left Wall", new Vector3(-(size.x+wall)*.5f,size.y*.5f,0), new Vector3(wall,size.y,size.z),boxMaterial,paint),
                Box(yard.Bin, "Bin Right Wall", new Vector3((size.x+wall)*.5f,size.y*.5f,0), new Vector3(wall,size.y,size.z),boxMaterial,paint)
            };
            var materials = new[] { bodies["左前轮"].GetComponentInChildren<Shape>().Material,
                bodies["左后轮"].GetComponentInChildren<Shape>().Material,
                vehicle.Shovel.GetComponentInChildren<Shape>().Material };
            vehicle.Contacts = materials.SelectMany((material, i) => new[] { yard.Terrain.Material, yard.Terrain.ParticleMaterial }
                .Select((surface, j) => Contact("Vehicle Contact " + i + j, material, surface, i < 2 ? 1 : .55f)))
                .Append(Contact("Grain To Bin", yard.Terrain.ParticleMaterial, boxMaterial, .6f)).ToArray();

            yard.Wait = Marker(yard.transform, "loader_wait", new Vector3(yard.PileCenterX, 0, .82f));
            yard.PileApproach = Marker(yard.transform, "pile_approach", new Vector3(yard.PileCenterX, 0, 1.00f));
            yard.ReverseClear = Marker(yard.transform, "reverse_clear", new Vector3(yard.PileCenterX, 0, -4.85f));
            yard.BoxApproach = Marker(yard.transform, "bin_approach", new Vector3(1.05f, 0, 1.10f));
            yard.BoxDock = Marker(yard.transform, "bin_dock", new Vector3(1.05f, 0, 1.86f));
            yard.BoxExit = Marker(yard.transform, "bin_exit", new Vector3(1.05f, 0, 1.10f));

            yard.ReturnClear = Marker(yard.transform, "bin_return_clear", new Vector3(1.05f, 0, -5.15f));

            var particle = AssetDatabase.LoadAssetAtPath<GameObject>(Folder + "/Dry Grain.prefab");
            if (particle == null)
            {
                GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                Object.DestroyImmediate(sphere.GetComponent<Collider>());
                sphere.GetComponent<MeshRenderer>().sharedMaterial = Paint("Dry Grain Paint", new Color(.53f, .32f, .14f));
                particle = PrefabUtility.SaveAsPrefabAsset(sphere, Folder + "/Dry Grain.prefab");
                Object.DestroyImmediate(sphere);
            }
            var renderer = terrainObject.AddComponent<DeformableTerrainParticleRenderer>();
            renderer.GranuleInstance = particle;

            var camera = new GameObject("Main Camera").AddComponent<Camera>();
            camera.tag = "MainCamera";
            camera.transform.position = new Vector3(6.8f, 6.2f, -7.2f);
            camera.transform.LookAt(new Vector3(0, 0, 1.2f));
            camera.fieldOfView = 45;
            var light = new GameObject("Sun").AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.2f;
            light.transform.rotation = Quaternion.Euler(48, -25, 0);
            AssetDatabase.SaveAssets();
            EditorSceneManager.SaveScene(scene, ScenePath);
        }

        static Transform Marker(Transform parent, string name, Vector3 world)
        {
            var item = new GameObject(name).transform;
            item.SetParent(parent);
            item.position = world;
            item.rotation = Quaternion.identity;
            return item;
        }

        static Box Box(Transform parent, string name, Vector3 center, Vector3 size, ShapeMaterial material, Material paint)
        {
            var view = GameObject.CreatePrimitive(PrimitiveType.Cube);
            view.name = name + " Visual";
            Object.DestroyImmediate(view.GetComponent<Collider>());
            view.GetComponent<MeshRenderer>().sharedMaterial = paint;
            var root = new GameObject(name);
            root.transform.SetParent(parent, false);
            root.transform.localPosition = center;
            view.transform.SetParent(root.transform, false);
            view.transform.localScale = size;
            var box = root.AddComponent<Box>();
            box.HalfExtents = size * .5f;
            box.Material = material;
            return box;
        }

        static T Asset<T>(string name, Func<T> create) where T : Object
        {
            string path = Folder + "/" + name + ".asset";
            T asset = AssetDatabase.LoadAssetAtPath<T>(path);
            if (asset != null) return asset;
            asset = create();
            AssetDatabase.CreateAsset(asset, path);
            return asset;
        }

        static Material Paint(string name, Color color)
        {
            var material = Asset(name, () => new Material(Shader.Find("Standard")));
            material.color = color;
            material.enableInstancing = true;
            EditorUtility.SetDirty(material);
            return material;
        }

        static ContactMaterial Contact(string name, ShapeMaterial a, ShapeMaterial b, float coefficient)
        {
            var material = Asset(name, () => ScriptAsset.Create<ContactMaterial>());
            material.Material1 = a;
            material.Material2 = b;
            material.FrictionCoefficients = Vector2.one * coefficient;
            material.Restitution = 0;
            EditorUtility.SetDirty(material);
            return material;
        }
    }
}
