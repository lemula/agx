using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEditor;

namespace ShantuiYard.Editor
{
    // Editor geometry in metres. The existing S02 height field and H03 weighing
    // structure remain the active AGX work cell. The other bays are scan targets.
    public static class IndoorHall
    {
        const string Materials = "Assets/control/ShantuiYard/Materials";
        const string Folder = Materials + "/Hall";
        const int Props = 22, Walls = 23, Ceiling = 24;

        public static Transform Build(YardDriver job)
        {
            if (!AssetDatabase.IsValidFolder(Folder)) AssetDatabase.CreateFolder(Materials, "Hall");
            var hall = new Factory();
            hall.Adapt(job);
            hall.Shell();
            hall.Bays();
            hall.Line();
            hall.Bake();
            AssetDatabase.SaveAssets();
            return hall.Root;
        }

        static T Asset<T>(string id, System.Func<T> create) where T : Object
        {
            string path = Folder + "/" + id + ".asset";
            var item = AssetDatabase.LoadAssetAtPath<T>(path);
            if (!item) {
                item = create();
                item.name = id;
                AssetDatabase.CreateAsset(item, path);
            }
            if (item.name != id) item.name = id;
            EditorUtility.SetDirty(item);
            return item;
        }

        static Material Paint(string id, string rgb, bool luminous = false)
        {
            var m = Asset("Finish " + id, () => new Material(Shader.Find("Standard")));
            ColorUtility.TryParseHtmlString("#" + rgb, out var c);
            m.color = c;
            m.SetFloat("_Glossiness", .2f);
            if (luminous) {
                m.EnableKeyword("_EMISSION");
                m.SetColor("_EmissionColor", c * 1.1f);
            }
            return m;
        }

        sealed class Factory
        {
            public readonly Transform Root = new GameObject("Aggregate hall | 78 x 48 m").transform;
            readonly Dictionary<(Material paint, int layer), List<CombineInstance>> batches =
                new Dictionary<(Material, int), List<CombineInstance>>();
            readonly Material
                steel = Paint("Steel", "324A5B"), dark = Paint("Anthracite", "1E2D39"),
                zinc = Paint("Zinc", "738992"), panel = Paint("Siding", "AFBCC3"),
                slab = Paint("Apron", "858D90"), concrete = Paint("Concrete", "A2A19C"),
                white = Paint("White", "EBEDE3"), yellow = Paint("Amber", "FFB60B"),
                red = Paint("Rim", "CD3529"), blue = Paint("Enamel", "075969"),
                lamp = Paint("LED", "FFF4D3", true), glass = Paint("Clerestory", "B4D2E4", true);
            readonly Mesh cube;
            readonly Transform obstacles;
            readonly Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            public Factory()
            {
                var block = GameObject.CreatePrimitive(PrimitiveType.Cube);
                cube = block.GetComponent<MeshFilter>().sharedMesh;
                Object.DestroyImmediate(block);
                obstacles = Child("Laser geometry", Root);
            }

            static Transform Child(string name, Transform parent)
            {
                var t = new GameObject(name).transform;
                t.SetParent(parent, false);
                return t;
            }

            // Batch decorative steelwork by finish; keep independent range returns
            // for solid parts, without a second dynamics simulation.
            void Box(Material paint, float x, float y, float z, float sx, float sy, float sz,
                     int layer = 0, float angle = 0)
            {
                var scale = new Vector3(sx, sy, sz);
                var position = new Vector3(x, y, z);
                var rotation = Quaternion.Euler(angle, 0, 0);
                if (layer == Props || layer == Walls) {
                    var t = Child(layer == Walls ? "Hall wall" : "Structure", obstacles);
                    t.gameObject.layer = layer;
                    t.SetPositionAndRotation(position, rotation);
                    t.gameObject.AddComponent<BoxCollider>().size = scale;
                }
                if (!paint) return;
                var key = (paint, layer == Ceiling ? Ceiling : 0);
                if (!batches.TryGetValue(key, out var group)) batches[key] = group = new List<CombineInstance>();
                group.Add(new CombineInstance {
                    mesh = cube, transform = Matrix4x4.TRS(position, rotation, scale)
                });
            }

            public void Bake()
            {
                foreach (var pair in batches) {
                    var mat = pair.Key.paint;
                    int layer = pair.Key.layer;
                    string id = (layer == Ceiling ? "Roof " : "Structure ") + mat.name;
                    var mesh = Asset(id, () => new Mesh());
                    mesh.Clear();
                    mesh.CombineMeshes(pair.Value.ToArray());
                    var t = Child(id, Root);
                    t.gameObject.layer = layer;
                    t.gameObject.AddComponent<MeshFilter>().sharedMesh = mesh;
                    var r = t.gameObject.AddComponent<MeshRenderer>();
                    r.sharedMaterial = mat;
                    if (layer == Ceiling) r.shadowCastingMode = ShadowCastingMode.Off;
                }
            }

            void Label(string text, float x, float y, float z, float size, float yaw = 0)
            {
                var t = Child(text, Root);
                t.SetPositionAndRotation(new Vector3(x, y, z), Quaternion.Euler(0, yaw, 0));
                var label = t.gameObject.AddComponent<TextMesh>();
                label.font = font;
                label.GetComponent<MeshRenderer>().sharedMaterial = font.material;
                label.anchor = TextAnchor.MiddleCenter;
                label.alignment = TextAlignment.Center;
                label.fontSize = 76;
                label.characterSize = size;
                label.color = Color.white;
                label.text = text;
            }

            public void Adapt(YardDriver job)
            {
                for (int i = job.Bay.childCount - 1; i >= 0; --i) {
                    var part = job.Bay.GetChild(i).gameObject;
                    switch (part.name) {
                        case "Divider": case "End wall":
                            part.layer = Props;
                            if (!part.GetComponent<Collider>()) part.AddComponent<BoxCollider>();
                            break;
                        case "Side cladding": case "End cladding": case "Apron wall":
                        case "Apron wall | collision": case "Post": case "Post base":
                        case "Purlin": case "Station panel": case "Bay ID":
                            Object.DestroyImmediate(part);
                            break;
                    }
                }
                foreach (var part in job.Hopper.GetComponentsInChildren<MeshFilter>()) {
                    switch (part.name) {
                        case "Closed base": case "End wall": case "Side wall":
                            part.gameObject.layer = Props;
                            if (!part.GetComponent<Collider>()) part.gameObject.AddComponent<BoxCollider>();
                            break;
                    }
                }
            }

            public void Shell()
            {
                // Extend the apron outside the original 51.2 m square work cell.
                Box(slab, 18, -.088f, -8, 78, .17f, 48);
                Box(null, 41.3f, -.09f, -8, 31.4f, .18f, 48, Props);
                Box(null, 2.3f, -.09f, -28.8f, 46.6f, .18f, 6.4f, Props);
                foreach (float z in new[] { -32.1f, 16.1f }) {
                    float sign = z < 0 ? 1 : -1;
                    Box(panel, 18, 5.25f, z, 78.4f, 10.5f, .2f, Walls);
                    Box(concrete, 18, 1.3f, z + sign * .11f, 78, 2.6f, .09f);
                    Box(blue, 18, 2.58f, z + sign * .16f, 78, .27f, .08f);
                    for (int i = 0; i < 195; i++)
                        Box(zinc, -20.8f + .4f * i, 6.5f, z + sign * .105f, .024f, 7.6f, .04f);
                    for (int i = 0; i < 13; i++) {
                        float x = -18 + 6 * i;
                        Box(steel, x, 7.9f, z + sign * .15f, 5.89f, 2.24f, .13f);
                        for (int j = -2; j <= 2; j++)
                            Box(glass, x + 1.16f * j, 7.9f, z + sign * .23f, 1.1f, 2, .05f);
                    }
                }
                foreach (float x in new[] { -21.1f, 57.1f }) {
                    float sign = x < 0 ? 1 : -1;
                    Box(panel, x, 5.25f, -8, .2f, 10.5f, 48, Walls);
                    Box(blue, x + sign * .11f, 2.6f, -8, .1f, .3f, 48);
                    for (int i = 0; i < 9; i++)
                        Box(steel, x + sign * .21f, 5.15f, -31.7f + i * 5.91f, .24f, 10.3f, .3f, Props);
                    foreach (float z in new[] { -9, -21 }) {
                        Box(steel, x + sign * .24f, 3.07f, z, .27f, 6.14f, 5.95f);
                        for (int k = 0; k < 19; k++)
                            Box(zinc, x + sign * .41f, .155f + k * .308f, z, .09f, .29f, 5.48f);
                        Box(yellow, x + sign * .47f, .2f, z, .04f, .23f, 5.48f);
                    }
                }
                Box(panel, 18, 10.62f, -8, 78, .24f, 48, Ceiling);
                for (int i = 0; i < 14; i++) {
                    float x = -20.7f + i * 5.95f;
                    foreach (float z in new[] { -31.6f, 15.6f }) {
                        Box(steel, x, 5.15f, z, .36f, 10.3f, .43f, Props);
                        Box(yellow, x, .8f, z, .47f, 1.6f, .5f, Props);
                    }
                    Box(steel, x, 9.27f, -8, .19f, .17f, 47.3f, Ceiling);
                    Box(steel, x, 10.38f, -8, .24f, .21f, 47.3f, Ceiling);
                    for (int k = 0; k < 32; k++)
                        Box(steel, x, 9.83f, -31.25f + 1.5f * k, .09f, .09f, 1.86f, Ceiling, k % 2 == 0 ? 36 : -36);
                    if (i == 13) continue;
                    for (int j = 0; j < 6; j++) {
                        float z = -28 + 8 * j;
                        Box(glass, x + 2.98f, 10.44f, z, 5.46f, .09f, 1.28f, Ceiling);
                        Box(dark, x, 9.1f, z, .55f, .19f, 2.5f, Ceiling);
                        Box(lamp, x, 8.99f, z, .49f, .05f, 2.38f, Ceiling);
                    }
                }
                for (int j = 0; j < 13; j++)
                    Box(zinc, 18, 10.21f, -31.9f + 3.98f*j, 78, .16f, .13f, Ceiling);
                // The roof and overhead lights are on a survey camera cutaway layer.
                if (Camera.main && Camera.main.transform.position.y > 10.5f)
                    Camera.main.cullingMask &= ~(1 << Ceiling);
            }

            void Heap(int id, float x, string rgb, float height)
            {
                // Stationary secondary stock: noisy aggregate surface and texture
                // share a mesh with the scan target, including the sloping toe.
                const int n = 65;
                var m = Asset("Stock S0" + id, () => new Mesh());
                m.Clear();
                var points = new Vector3[n*n];
                var uv = new Vector2[points.Length];
                var indices = new List<int>();
                var random = new System.Random(1300 + id);
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < n; i++) {
                        int k = i + n*j;
                        float u = (i-32)/32f, v = (j-32)/32f;
                        float ripple = Mathf.PerlinNoise(2.8f*u + id*6, 2.8f*v + 8);
                        float d = Mathf.Sqrt(u*u + v*v) + .1f*Mathf.Sin(id+6*v)*u;
                        float y = height*(1.03f-d) + .43f*(ripple-.5f) + .115f*((float)random.NextDouble()-.5f);
                        points[k] = new Vector3(5.55f*u, Mathf.Min(y, 4.3f*(1-Mathf.Max(Mathf.Abs(u),Mathf.Abs(v))))-.02f, 5.65f*v);
                        uv[k] = new Vector2(3*u, 3*v);
                        if (i==0 || j==0) continue;
                        indices.AddRange(new[]{k-n-1,k-1,k,k-n-1,k,k-n});
                    }
                m.vertices = points;
                m.uv = uv;
                m.triangles = indices.ToArray();
                m.RecalculateNormals();
                var obj = Child("S0" + id + " | inventory", Root).gameObject;
                obj.transform.position = new Vector3(x,0,6.68f);
                obj.layer = Props;
                obj.AddComponent<MeshFilter>().sharedMesh = m;
                obj.AddComponent<MeshCollider>().sharedMesh = m;
                var mat = Paint("Stone S0" + id, rgb);
                var noise = Asset("Grading S0" + id, () => new Texture2D(128,128,TextureFormat.RGB24,true));
                var pixels = new Color32[128*128];
                for (int k=0;k<pixels.Length;k++) {
                    float grain = .44f + .56f*(float)random.NextDouble();
                    pixels[k] = new Color(grain, grain, grain, 1);
                }
                noise.SetPixels32(pixels);
                noise.Apply();
                mat.mainTexture = noise;
                obj.AddComponent<MeshRenderer>().sharedMaterial = mat;
            }

            public void Bays()
            {
                var names = new[] { "CRUSHED ROCK", "DRY SAND", "STONE FINES", "M-SAND", "GRAVEL", "RESERVE" };
                var colours = new[] { "849099", "", "BCC4C8", "CEA677", "907765" };
                var heights = new[] { 3.45f, 0, 2.95f, 2.65f, 3.2f };
                Box(steel,18.45f,5.97f,.21f,74,.33f,.41f,Props);
                for (int i = 0; i < 7; i++) {
                    float x = (i-1.5f)*12.3f;
                    Box(steel,x,4.19f,.21f,.27f,3.38f,.32f,Props);
                    Box(steel,x,7.56f,.21f,.12f,3.22f,.12f,Ceiling);
                    if (i==1 || i==2) continue;
                    Box(concrete,x,1.25f,6.25f,.3f,2.5f,12.5f,Props);
                    Box(yellow,x,2.32f,6.24f,.313f,.095f,12.5f);
                    for (int k=0; k<12; k++)
                        Box(k%2==0 ? dark : yellow,x,.102f+k*.202f,-.009f,.303f,.202f,.02f);
                }
                for (int i = 0; i < 6; i++) {
                    float x = (i-1)*12.3f;
                    if (i != 1) {
                        Box(concrete,x,1.25f,12.65f,12.3f,2.5f,.30f,Props);
                        if (i != 5) Heap(i+1,x,colours[i],heights[i]);
                    }
                    // Keep a clear centre above S02 for the machine-readable target.
                    Box(blue,x+3.02f,4.7f,.21f,4.08f,1.6f,.11f,Props);
                    Box(yellow,x+3.02f,3.94f,.145f,4.08f,.09f,.025f);
                    Box(steel,x+3.02f,5.66f,.21f,.1f,.39f,.1f);
                    Label("S0"+(i+1),x+3.02f,4.99f,.14f,.112f);
                    Label(names[i],x+3.02f,4.32f,.14f,.045f);
                    foreach (int s in new[]{-1,1}) {
                        Box(white,x+5.98f*s,1.29f,1.17f,.03f,2.35f,.18f);
                        for (int k=1;k<10;k++) Box(dark,x+5.955f*s,.24f*k,1.17f,.035f,.036f,k%2==0 ? .3f : .18f);
                        if(i!=1) Box(yellow,x+s*2.35f,.016f,-1.17f,.085f,.01f,3.21f);
                    }
                }
            }

            public void Line()
            {
                int[] ids = {2,3,4,5,6,1};
                for (int j=0;j<ids.Length;j++) {
                    float z = -2.8f - j*5;
                    if (ids[j]!=3) {
                        Box(dark,14.5f,.18f,z,3.4f,.12f,4.4f,Props);
                        foreach (int s in new[]{-1,1}) {
                            Box(steel,14.5f+s*1.65f,.845f,z,.1f,1.21f,4.4f,Props);
                            Box(steel,14.5f,.845f,z+s*2.15f,3.2f,1.21f,.1f,Props);
                            Box(red,14.5f+s*1.65f,1.37f,z,.11f,.16f,4.4f);
                            Box(red,14.5f,1.37f,z+s*2.15f,3.2f,.16f,.11f);
                            for(int i=0;i<5;i++) Box(dark,12.9f+i*.8f,.765f,z+s*2.22f,.08f,1.05f,.04f);
                            foreach (float x in new[]{12.96f,16.04f}) Box(dark,x,.06f,z+s*2.03f,.25f,.12f,.25f);
                        }
                        for (int i=0;i<20;i++)
                            Box(i%2==0?yellow:dark,12.79f,.39f,z+(i-9.5f)*.21f,.015f,.17f,.21f);
                        Label("H0"+ids[j],12.78f,.87f,z,.07f,90);
                    }
                    // Behind the mouth, beyond the working envelope of the bucket.
                    Box(dark,16.65f,2.9f,z+2.32f,.15f,5.8f,.15f,Props);
                    Box(yellow,16.65f,1.07f,z+2.32f,.175f,2.14f,.175f,Props);
                    Box(blue,16.6f,4.2f,z+1.48f,.13f,1.46f,1.31f,Props);
                    Label("H0"+ids[j],16.52f,4.2f,z+1.48f,.073f,90);
                    Box(steel,16.65f,5.33f,z+1.45f,.10f,.8f,.1f);
                    foreach (float y in new[]{.52f,1.05f})
                        Box(yellow,17.22f,y,z,.08f,.08f,5,Props);
                    for (int k=0;k<3;k++)
                        Box(yellow,17.22f,.55f,z+2.45f-k*1.65f,.09f,1.1f,.09f,Props);
                    for (int s=-1;s<=1;s+=2)
                        Box(white,11.29f,.018f,z+2.25f*s,3f,.01f,.09f);
                }
                Box(steel,16.65f,5.77f,-15.3f,.23f,.24f,30,Props);
                Box(dark,16.65f,2.9f,-30.1f,.15f,5.8f,.15f,Props);
                Box(dark,18.35f,.01f,-15.3f,.39f,.018f,30);
                for (int i=0;i<200;i++)
                    Box(zinc,18.35f,.021f,-30.22f+i*.15f,.35f,.01f,.064f);
                for (int i=0;i<20;i++)
                    Box(white,-9.7f,.017f,-30.9f+i*1.5f,.095f,.012f,.88f);
            }
        }
    }
}
