using System.IO;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Rendering;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    public static class DualYardBuilder
    {
        const string Root = "Assets/control/ShantuiYard/";
        public const string Scene = Root + "Scenes/ShantuiDual.unity";
        const float RockX = -12.3f, ReceiverZ = -12.8f;

        [MenuItem("Tools/Shantui Yard/Open dual yard")]
        public static void Open()
        {
            if (!EditorApplication.isPlaying && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(Scene);
        }

        [MenuItem("Tools/Shantui Yard/Rebuild dual yard")]
        public static void Build()
        {
            if (EditorApplication.isPlaying ||
                (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())) return;
            var scene = EditorSceneManager.OpenScene(IndoorBuilder.Scene);
            var job = Object.FindObjectOfType<YardDriver>();
            if (!job || !job.Shovel || !job.Rig || !job.Hopper)
                throw new InvalidDataException("ShantuiIndoor is missing its shovel, sensor rig or H03 scale.");
            var dual = job.gameObject.AddComponent<DualYard>();
            job.name = "S01 + S02 | ROS 2 dispatch";
            job.enabled = false;
            job.gameObject.AddComponent<DispatchPanel>();
            job.Rig.CrossTraffic = true;
            job.Rig.ReturnTraffic = false;
            var inventory = job.Rig.Hall.Find("S01 | inventory");
            if (!inventory) throw new InvalidDataException("Cannot replace S01 stock mesh.");
            Object.DestroyImmediate(inventory.gameObject);
            AddRockPile(job, dual);
            // The wall at x=-6.15 is already part of the S02 bay. The other two
            // are visible to the existing lidar but still need AGX collision.
            Collision(job.Bay, "S01 | West divider", new Vector3(-18.45f,1.25f,6.25f), new Vector3(.3f,2.5f,12.5f));
            Collision(job.Bay, "S01 | Back wall", new Vector3(RockX,1.25f,12.65f), new Vector3(12.3f,2.5f,.3f));
            dual.RockHopper = HopperBuilder.Build(new Vector3(12.8f,0,ReceiverZ), existingRockShell: true);
            AddSensors(job.Rig, dual);
            AssetDatabase.SaveAssets();
            if (!EditorSceneManager.SaveScene(scene, Scene)) throw new IOException(Scene);
        }

        static T Asset<T>(string name, System.Func<T> make) where T : Object
        {
            string path = Root + "Materials/" + name + ".asset";
            var item = AssetDatabase.LoadAssetAtPath<T>(path);
            if (!item) {
                item = make();
                AssetDatabase.CreateAsset(item, path);
            }
            EditorUtility.SetDirty(item);
            return item;
        }

        static AGXUnity.Collide.Box Collision(Transform parent, string title, Vector3 at, Vector3 size)
        {
            var part = new GameObject(title);
            part.transform.SetParent(parent, false);
            part.transform.position = at;
            var shape = part.AddComponent<AGXUnity.Collide.Box>();
            shape.HalfExtents = .5f * size;
            return shape;
        }

        static TerrainLayer RockLayer()
        {
            var source = AssetDatabase.LoadAssetAtPath<Texture2D>(Root + "Materials/Hall/Grading S01.asset");
            var texture = Asset("Rock face", () =>
                new Texture2D(source.width, source.height, TextureFormat.RGB24, true));
            var pixels = source.GetPixels();
            for (int i = 0; i < pixels.Length; ++i) pixels[i] *= new Color(.52f,.565f,.60f);
            texture.SetPixels(pixels);
            texture.Apply();
            var layer = Asset("Crushed rock layer", () => new TerrainLayer());
            layer.diffuseTexture = texture;
            layer.tileSize = Vector2.one * 2.8f;
            layer.smoothness = .05f;
            return layer;
        }

        static void AddRockPile(YardDriver job, DualYard dual)
        {
            // One heightfield so the same shovel and granular system travel between
            // both sources without reinitialising the machine or editing Haul bed.
            var src = job.Surface.terrainData;
            var data = Asset("Dual bed", () => new TerrainData());
            int n = src.heightmapResolution, m = src.alphamapResolution;
            int shift = Mathf.RoundToInt(-RockX / src.heightmapScale.x);
            if (n != 513 || m != 512 || shift != 123 || src.terrainLayers.Length != 2)
                throw new InvalidDataException("Expected the 10 cm ShantuiIndoor haul grid.");
            data.heightmapResolution = n;
            data.size = src.size;
            var heights = src.GetHeights(0, 0, n, n);
            for (int z=0; z<n; ++z)
                for (int x=0; x+shift<n; ++x)
                    heights[z,x] = Mathf.Max(heights[z,x], heights[z,x+shift]);
            data.SetHeights(0, 0, heights);
            var stone = RockLayer();
            var layers = src.terrainLayers;
            data.terrainLayers = new[] { layers[0], layers[1], stone };
            data.alphamapResolution = m;
            var mask = src.GetAlphamaps(0, 0, m, m);
            var paint = new float[m,m,3];
            for (int z=0; z<m; ++z)
                for (int x=0; x<m; ++x) {
                    float sand = mask[z,x,1], rock = x+shift < m ? mask[z,x+shift,1] : 0;
                    paint[z,x,0] = 1 - sand - rock;
                    paint[z,x,1] = sand;
                    paint[z,x,2] = rock;
                }
            data.SetAlphamaps(0, 0, paint);
            job.Surface.GetComponent<Terrain>().terrainData = data;
            job.Surface.terrainData = data;

            var gravel = Asset("Crushed rock", () => ScriptAsset.Create<DeformableTerrainMaterial>());
            gravel.SetPresetNameAndUpdateValues("gravel_1");
            var volume = new GameObject("S01 | Gravel patch");
            volume.transform.SetParent(job.Terrain.transform, false);
            volume.transform.position = new Vector3(RockX, 1.2f, 6.85f);
            var patch = dual.RockPatch = volume.AddComponent<TerrainMaterialPatch>();
            patch.TerrainMaterial = gravel;
            patch.RenderLayer = stone;
            patch.DisableShapes = patch.DisableVisuals = true;
            patch.OverrideVisuals = false;
            var box = Collision(volume.transform, "S01 | Voxel mask", volume.transform.position,
                                new Vector3(10.8f, 3.5f, 11.1f));
            // TerrainMaterialPatch uses the visual when activating the mask, then
            // disables both. The volume must never become a wall around the pile.
            ShapeVisual.Create(box).GetComponent<MeshRenderer>().enabled = false;
        }

        static void AddSensors(IndoorRig rig, DualYard dual)
        {
            var hall = rig.Hall;
            var steel = AssetDatabase.LoadAssetAtPath<Material>(Root + "Materials/Hall/Finish Anthracite.asset");
            IndoorBuilder.Board(hall, steel, new Vector3(RockX,4.5f,.05f), 0,
                IndoorBuilder.Tag(1,"000000000000011110010010010100000000"));
            // In the source scene code 14 was the deliberately wrong H03 tag.
            dual.RockDestination = IndoorBuilder.Board(hall, steel, new Vector3(16.45f,4.2f,ReceiverZ), 90,
                rig.WrongMaterial);
            rig.WrongMaterial = IndoorBuilder.Tag(15,"000000000100001100000110011100000000");
            // Baffles hide the adjacent code at oblique angles, clear of the
            // overhead footprint and the target code's central 1.2 m square.
            foreach (var face in new[] { rig.Destination, dual.RockDestination })
                foreach (int side in new[]{-1,1}) {
                    var shield = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    Object.DestroyImmediate(shield.GetComponent<Collider>());
                    shield.name = "ID side baffle";
                    shield.transform.SetParent(face.transform.parent, false);
                    shield.transform.localPosition = new Vector3(.70f * side,0,-.19f);
                    shield.transform.localScale = new Vector3(.02f,1.62f,.38f);
                    shield.GetComponent<Renderer>().sharedMaterial = steel;
                }
            dual.RockOverhead = Object.Instantiate(rig.Overhead, hall, false);
            dual.RockOverhead.name = "H04 | Level depth";
            dual.RockOverhead.transform.position = new Vector3(14.5f,7.5f,ReceiverZ);
            foreach (string part in new[] { "Depth camera", "Depth suspension" }) {
                var clone = Object.Instantiate(hall.Find(part), hall, false);
                clone.name = "H04 | " + part;
                clone.position += Vector3.forward * (ReceiverZ - rig.Overhead.transform.position.z);
            }
        }
    }
}
