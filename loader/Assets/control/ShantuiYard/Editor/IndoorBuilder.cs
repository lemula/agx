using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace ShantuiYard.Editor
{
    public static class IndoorBuilder
    {
        const string Root = "Assets/control/ShantuiYard/";
        const string Folder = Root + "Materials/Hall/";
        public const string Scene = Root + "Scenes/ShantuiIndoor.unity";

        [MenuItem("Tools/Shantui Yard/Open indoor perception")]
        public static void Open()
        {
            if (!EditorApplication.isPlaying && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(Scene);
        }

        [MenuItem("Tools/Shantui Yard/Rebuild indoor perception")]
        public static void Build()
        {
            if (EditorApplication.isPlaying ||
                (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())) return;
            var scene = EditorSceneManager.OpenScene(Root + "Scenes/ShantuiYardDemo.unity");
            var job = Object.FindObjectOfType<YardDriver>();
            var hall = IndoorHall.Build(job);
            var rig = job.Rig = job.gameObject.AddComponent<IndoorRig>();
            rig.Hall = hall;
            var steel = AssetDatabase.LoadAssetAtPath<Material>(Folder + "Finish Anthracite.asset");
            var yellow = AssetDatabase.LoadAssetAtPath<Material>(Folder + "Finish Amber.asset");
            var red = AssetDatabase.LoadAssetAtPath<Material>(Folder + "Finish Rim.asset");
            var zinc = AssetDatabase.LoadAssetAtPath<Material>(Folder + "Finish Zinc.asset");
            var rear = job.Drive.Rear;
            rig.Mast = Child(rear, "Roof | 360 lidar and IMU", Vector3.zero);
            rig.Mast.SetPositionAndRotation(rear.position + 3.66f * Vector3.up,
                Quaternion.LookRotation(Vector3.ProjectOnPlane(rear.forward, Vector3.up)));
            Part(rig.Mast, "Mast", new Vector3(0,-1,0), new Vector3(.095f,1.9f,.095f), steel);
            Part(rig.Mast, "Bracket", new Vector3(0,-.245f,.09f), new Vector3(.32f,.06f,.34f), yellow);
            Part(rig.Mast, "Lidar", Vector3.zero, new Vector3(.22f,.09f,.22f), steel, PrimitiveType.Cylinder);
            Part(rig.Mast, "Cap", Vector3.up*.10f, new Vector3(.24f,.015f,.24f), zinc, PrimitiveType.Cylinder);
            Part(rig.Mast, "RGB body", new Vector3(0,-.14f,.15f), new Vector3(.17f,.105f,.15f), steel);
            rig.Front = CameraAt(rig.Mast, "Front RGB | 480 x 320", new Vector3(0,-.14f,.25f));
            rig.Front.transform.localRotation = Quaternion.Euler(12,0,0);
            rig.Front.fieldOfView = 68;
            rig.Front.aspect = 480f/320;
            rig.Overhead = CameraAt(hall, "H03 | Level depth", new Vector3(14.5f,7.5f,-7.8f));
            rig.Overhead.transform.rotation = Quaternion.LookRotation(Vector3.down, Vector3.forward);
            rig.Overhead.orthographic = true;
            rig.Overhead.orthographicSize = 2.05f;
            rig.Overhead.aspect = 62f/82;
            rig.Overhead.farClipPlane = 10f;
            rig.RangeShader = AssetDatabase.LoadAssetAtPath<Shader>(Root+"Runtime/Overhead.shader");
            Part(hall,"Depth camera",new Vector3(14.5f,7.64f,-7.8f),new Vector3(.38f,.22f,.25f),steel);
            Part(hall,"Depth suspension",new Vector3(14.5f,8.5f,-7.8f),new Vector3(.06f,1.7f,.06f),zinc);

            rig.TestCrate = Part(hall,"Obstacle test | pallet",new Vector3(0,.7f,.75f),
                new Vector3(1.3f,1.4f,.9f),red);
            rig.TestCrate.gameObject.AddComponent<BoxCollider>();
            rig.TestCrate.gameObject.layer = 22;
            foreach (float x in new[] {-.31f,.31f})
                Part(rig.TestCrate,"Strap",new Vector3(x,0,0),new Vector3(.08f,1.015f,1.015f),yellow);
            rig.TestCrate.gameObject.SetActive(false);

            // DICT_4X4_50. Printed codes include a black frame and a separate white quiet zone.
            Board(hall, steel, new Vector3(0,4.5f,.05f),0,
                Tag(2,"000000000110000110000100011010000000"));
            rig.Destination = Board(hall, steel, new Vector3(16.45f,4.2f,-7.8f),90,
                Tag(13,"000000000100010100000000011110000000"));
            rig.WrongMaterial = Tag(14,"000000000100001000010110000010000000");
            Camera.main.cullingMask &= ~(1 << 24);
            AssetDatabase.SaveAssets();
            if (!EditorSceneManager.SaveScene(scene, Scene)) throw new IOException(Scene);
        }

        static Transform Child(Transform parent, string id, Vector3 at)
        {
            var t = new GameObject(id).transform;
            t.SetParent(parent, false);
            t.localPosition = at;
            return t;
        }

        static Camera CameraAt(Transform parent, string id, Vector3 at)
        {
            var c = Child(parent,id,at).gameObject.AddComponent<Camera>();
            c.enabled = false;
            c.nearClipPlane = .08f;
            c.farClipPlane = 95;
            c.clearFlags = CameraClearFlags.SolidColor;
            c.backgroundColor = Color.black;
            c.allowHDR = c.allowMSAA = false;
            return c;
        }

        static Transform Part(Transform parent, string name, Vector3 at, Vector3 size,
                              Material mat, PrimitiveType kind=PrimitiveType.Cube)
        {
            var go = GameObject.CreatePrimitive(kind);
            Object.DestroyImmediate(go.GetComponent<Collider>());
            go.name = name;
            go.transform.SetParent(parent,false);
            go.transform.localPosition = at;
            go.transform.localScale = size;
            go.GetComponent<Renderer>().sharedMaterial = mat;
            return go.transform;
        }

        internal static Renderer Board(Transform hall, Material metal, Vector3 at, float yaw, Material tag)
        {
            var t = Child(hall,tag.name,at);
            t.localRotation = Quaternion.Euler(0,yaw,0);
            Part(t,"Backing",new Vector3(0,0,.033f),new Vector3(1.65f,1.65f,.055f),metal);
            foreach(float x in new[]{-.55f,.55f})
                Part(t,"Clamp",new Vector3(x,1.14f,.16f),new Vector3(.055f,.76f,.07f),metal);
            var face = Part(t,"Printed ID",Vector3.zero,new Vector3(1.6f,1.6f,1),tag,PrimitiveType.Quad);
            var r = face.GetComponent<Renderer>();
            r.shadowCastingMode = ShadowCastingMode.Off;
            return r;
        }

        internal static Material Tag(int id, string bits)
        {
            string stem = Folder + "ArUco " + id;
            var t = AssetDatabase.LoadAssetAtPath<Texture2D>(stem+".asset");
            if (!t) {
                t = new Texture2D(8,8,TextureFormat.RGB24,false);
                AssetDatabase.CreateAsset(t,stem+".asset");
            }
            t.filterMode = FilterMode.Point;
            t.wrapMode = TextureWrapMode.Clamp;
            for (int y=0;y<8;y++)
                for (int x=0;x<8;x++) {
                    bool white = x==0 || x==7 || y==0 || y==7 || bits[(y-1)*6+x-1]=='1';
                    t.SetPixel(x,7-y,white ? Color.white : Color.black);
                }
            t.Apply();
            EditorUtility.SetDirty(t);
            var m = AssetDatabase.LoadAssetAtPath<Material>(stem+".mat");
            if (!m) {
                m = new Material(Shader.Find("Unlit/Texture"));
                AssetDatabase.CreateAsset(m,stem+".mat");
            }
            m.mainTexture = t;
            EditorUtility.SetDirty(m);
            return m;
        }
    }
}
