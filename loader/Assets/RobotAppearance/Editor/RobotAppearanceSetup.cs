using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace RobotAppearance
{
    // This tool only edits MeshFilter visual meshes and renderer material slots.
    // AGX collision meshes, bodies, constraints and controllers stay untouched.
    public static class RobotAppearanceSetup
    {
        public const string Root = "Assets/RobotAppearance";
        public static readonly string[] Models = {
            "Assets/import/truck/truck.prefab",
            "Assets/import/excavator/卡特365_v3.prefab"
        };
        class Part
        {
            public Bounds bounds;
            public int count;
        }
        class Islands
        {
            public int[] parent;
            public Vector3[] points;
            public int[] triangles;
            public Dictionary<int, Part> parts = new Dictionary<int, Part>();
            public int Find(int i)
            {
                while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
                return i;
            }
            void Join(int a, int b) { a = Find(a); b = Find(b); if (a != b) parent[b] = a; }
            public Islands(MeshFilter filter, Transform root)
            {
                var mesh = filter.sharedMesh;
                var local = mesh.vertices;
                points = new Vector3[local.Length];
                parent = Enumerable.Range(0, local.Length).ToArray();
                triangles = mesh.triangles;
                var weld = new Dictionary<Vector3Int, int>();
                var matrix = root.worldToLocalMatrix * filter.transform.localToWorldMatrix;
                for (int i = 0; i < local.Length; ++i)
                {
                    points[i] = matrix.MultiplyPoint3x4(local[i]);
                    var key = Vector3Int.RoundToInt(points[i] * 100000f);
                    int previous;
                    if (weld.TryGetValue(key, out previous)) Join(i, previous);
                    else weld.Add(key, i);
                }
                for (int i = 0; i < triangles.Length; i += 3)
                { Join(triangles[i], triangles[i + 1]); Join(triangles[i], triangles[i + 2]); }
                for (int i = 0; i < points.Length; ++i)
                {
                    int id = Find(i);
                    Part part;
                    if (!parts.TryGetValue(id, out part))
                    { part = new Part { bounds = new Bounds(points[i], Vector3.zero) }; parts.Add(id, part); }
                    part.bounds.Encapsulate(points[i]); ++part.count;
                }
            }
        }

        public static string Describe()
        {
            var lines = new List<string>();
            foreach (var path in Models)
            {
                var root = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                foreach (var f in root.GetComponentsInChildren<MeshFilter>(true).Where(f => f.sharedMesh != null))
                {
                    var islands = new Islands(f, root.transform);
                    lines.Add(path + " | " + AnimationUtility.CalculateTransformPath(f.transform, root.transform) + " | " + islands.parts.Count);
                    foreach (var p in islands.parts.OrderByDescending(p => p.Value.count))
                        lines.Add(p.Key + " n=" + p.Value.count + " center=" + p.Value.bounds.center.ToString("F5") + " size=" + p.Value.bounds.size.ToString("F5"));
                }
            }
            File.WriteAllLines("/tmp/robot_parts.txt", lines);
            return "Saved " + lines.Count + " lines to /tmp/robot_parts.txt";
        }

        // Material slot order is stable so a second application is idempotent.
        enum Finish { Yellow, Orange, Rubber, Dark, Track, Chrome, Glass, Alloy }
        static Material[] Palette()
        {
            string[] names = { "Truck Engineering Yellow", "Excavator Safety Orange", "Tire Rubber", "Graphite Frame", "Track Steel", "Hydraulic Chrome", "Cab Glass", "Equipment Aluminium" };
            Color[] colors = { new Color(1f,.69f,.012f), new Color(1f,.31f,.015f), new Color(.035f,.041f,.047f), new Color(.075f,.085f,.095f), new Color(.39f,.405f,.42f), new Color(.72f,.77f,.80f), new Color(.105f,.17f,.205f), new Color(.56f,.60f,.64f) };
            float[] metal = { .18f,.16f,0f,.38f,.72f,.92f,.32f,.78f };
            float[] smooth = { .38f,.42f,.14f,.26f,.29f,.82f,.80f,.48f };
            var result = new Material[names.Length];
            for (int i = 0; i < result.Length; i++)
            {
                string path = Root + "/Materials/" + names[i] + ".mat";
                var material = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (material == null) { material = new Material(Shader.Find("Standard")); AssetDatabase.CreateAsset(material, path); }
                material.name = names[i]; material.color = colors[i];
                material.SetFloat("_Metallic", metal[i]); material.SetFloat("_Glossiness", smooth[i]);
                EditorUtility.SetDirty(material); result[i] = material;
            }
            return result;
        }

        static Finish TruckFinish(string part, string visual, Vector3 p, Part island)
        {
            if (part.StartsWith("前轮") || part.StartsWith("后轮"))
            {
                float axle = part.StartsWith("前轮") ? -.5082f : 0f;
                float radius = new Vector2(p.x - axle, p.z - .14938f).magnitude;
                return radius < .088f ? Finish.Yellow : Finish.Rubber;
            }
            if (part.StartsWith("活塞杆")) return Finish.Chrome;
            if (part.StartsWith("液压缸")) return Finish.Dark;
            if (part.StartsWith("蓄能器")) return Finish.Dark;
            if (part == "翻斗") return Finish.Yellow;
            if (part == "卡车架")
            {
                var b = island.bounds;
                // Small standalone CAD window panes, in the side-mounted cab.
                if (b.size.y < .001f && b.size.x > .025f && b.size.z > .025f && b.center.z > .44f) return Finish.Glass;
                if (b.center.x < -.64f && b.center.z > .44f && b.size.x < .05f && b.size.z > .05f) return Finish.Glass;
                // Slender rails, equipment pipes and fasteners are dark/silver.
                if (b.size.x < .015f && b.size.z > .05f) return Finish.Dark;
                if (b.size.magnitude < .03f) return Finish.Chrome;
                if (p.z < .135f) return Finish.Dark;
                return Finish.Yellow;
            }
            return Finish.Yellow;
        }

        static Finish ExcavatorFinish(string part, Vector3 p, Vector3 normal, Part island)
        {
            if (part.Contains("活塞杆")) return Finish.Chrome;
            if (part.Contains("液压缸")) return Finish.Dark;
            if (part == "底盘120")
            {
                var size = island.bounds.size;
                // Outer shoes and the broad tread contact faces are steel.
                // Chains, wheel housings and the middle chassis stay graphite.
                if (size.x > .08f && size.x < .115f && size.z < .05f) return Finish.Track;
                if (Mathf.Abs(p.x) > .218f) return Finish.Track;
                if (Mathf.Abs(p.x) > .15f && Mathf.Abs(normal.y) > .6f) return Finish.Track;
                return Finish.Dark;
            }
            if (part == "回转平台")
            {
                var b = island.bounds;
                if (b.size.magnitude < .08f && b.center.y > -.12f) return Finish.Alloy;
                if (b.center.z < -.35f && b.size.x < .09f) return Finish.Dark;
                if (b.center.x < -.1f && b.center.z > -.06f && b.size.y > .04f) return Finish.Alloy;
                if (b.center.x > .08f && b.center.z > -.05f && b.size.y > .1f) return Finish.Alloy;
                if (p.y < -.255f) return Finish.Dark;
                return Finish.Orange;
            }
            return Finish.Orange;
        }

        [MenuItem("Tools/Robots/Apply Reference Photo Colours")]
        public static void Apply()
        {
            if (EditorApplication.isPlaying) throw new InvalidOperationException("Exit Play before applying persistent materials.");
            var palette = Palette();
            var report = new List<string>();
            foreach (string path in Models)
            {
                bool truck = path.Contains("truck/truck");
                var root = PrefabUtility.LoadPrefabContents(path);
                try
                {
                    int index = 0;
                    foreach (var filter in root.GetComponentsInChildren<MeshFilter>(true).Where(f => f.sharedMesh != null))
                    {
                        var renderer = filter.GetComponent<MeshRenderer>(); if (renderer == null) continue;
                        string relative = AnimationUtility.CalculateTransformPath(filter.transform, root.transform);
                        string part = relative.Split('/')[0];
                        var data = new Islands(filter, root.transform);
                        var buckets = Enumerable.Range(0, palette.Length).Select(_ => new List<int>()).ToArray();
                        for (int j = 0; j < data.triangles.Length; j += 3)
                        {
                            int a = data.triangles[j], b = data.triangles[j + 1], c = data.triangles[j + 2];
                            var point = (data.points[a] + data.points[b] + data.points[c]) / 3;
                            var normal = Vector3.Cross(data.points[b] - data.points[a], data.points[c] - data.points[a]).normalized;
                            var island = data.parts[data.Find(a)];
                            var finish = truck ? TruckFinish(part, filter.name, point, island) : ExcavatorFinish(part, point, normal, island);
                            buckets[(int)finish].Add(a); buckets[(int)finish].Add(b); buckets[(int)finish].Add(c);
                        }
                        var used = Enumerable.Range(0, buckets.Length).Where(i => buckets[i].Count > 0).ToArray();
                        string meshPath = Root + "/RenderMeshes/" + (truck ? "Truck_" : "Excavator_") + index.ToString("D2") + ".asset";
                        var source = filter.sharedMesh;
                        var mesh = UnityEngine.Object.Instantiate(source);
                        mesh.name = part + "_Appearance";
                        mesh.subMeshCount = used.Length;
                        for (int i = 0; i < used.Length; i++) mesh.SetTriangles(buckets[used[i]], i, false);
                        // Keep all original vertices, normals, UVs and bounds unchanged.
                        if (mesh.vertexCount != source.vertexCount || mesh.triangles.Length != data.triangles.Length)
                            throw new InvalidOperationException("Visual topology mismatch: " + relative);
                        var existing = AssetDatabase.LoadAssetAtPath<Mesh>(meshPath);
                        if (existing == null)
                        {
                            AssetDatabase.CreateAsset(mesh, meshPath);
                            existing = mesh;
                        }
                        else { EditorUtility.CopySerialized(mesh, existing); UnityEngine.Object.DestroyImmediate(mesh); EditorUtility.SetDirty(existing); }
                        filter.sharedMesh = existing;
                        renderer.sharedMaterials = used.Select(i => palette[i]).ToArray();
                        report.Add(path + " | " + relative + " | " + string.Join(", ", used.Select(i => palette[i].name + "=" + buckets[i].Count / 3)));
                        index++;
                    }
                    PrefabUtility.SaveAsPrefabAsset(root, path);
                }
                finally { PrefabUtility.UnloadPrefabContents(root); }
            }
            AssetDatabase.SaveAssets();
            File.WriteAllLines(Root + "/material_assignment.txt", report);
            Debug.Log("Reference photo colours applied to " + report.Count + " visual meshes.");
        }

        public static string Render(string path, string destination)
        {
            var root = AssetDatabase.LoadAssetAtPath<GameObject>(path);
            var preview = new PreviewRenderUtility();
            try
            {
                bool truck = path.Contains("truck/truck");
                bool loader = path.Contains("loader/loader");
                var rotation = truck || loader ? Quaternion.Euler(-90, 0, 0) : Quaternion.identity;
                var bounds = new Bounds(); bool first = true;
                foreach (var filter in root.GetComponentsInChildren<MeshFilter>(true).Where(f => f.sharedMesh != null))
                {
                    var m = Matrix4x4.Rotate(rotation) * root.transform.worldToLocalMatrix * filter.transform.localToWorldMatrix;
                    var b = filter.sharedMesh.bounds;
                    for (int i = 0; i < 8; i++)
                    {
                        var p = m.MultiplyPoint3x4(b.center + Vector3.Scale(b.extents, new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1)));
                        if (first) { bounds = new Bounds(p, Vector3.zero); first = false; } else bounds.Encapsulate(p);
                    }
                }
                preview.BeginPreview(new Rect(0, 0, 1200, 900), GUIStyle.none);
                var camera = preview.camera;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(.12f, .145f, .18f);
                camera.orthographic = true;
                camera.orthographicSize = bounds.size.magnitude * .43f;
                camera.nearClipPlane = .01f; camera.farClipPlane = 100;
                var direction = truck || loader ? new Vector3(-1.4f, 1.25f, -1.7f) : new Vector3(1.5f, 1.0f, 1.8f);
                camera.transform.position = bounds.center + direction.normalized * bounds.size.magnitude * 3;
                camera.transform.LookAt(bounds.center);
                preview.ambientColor = new Color(.32f, .35f, .4f);
                preview.lights[0].intensity = 1.3f;
                preview.lights[0].transform.rotation = Quaternion.Euler(38, -35, 0);
                preview.lights[1].intensity = .8f;
                preview.lights[1].transform.rotation = Quaternion.Euler(25, 145, 0);
                foreach (var filter in root.GetComponentsInChildren<MeshFilter>(true).Where(f => f.sharedMesh != null))
                {
                    var r = filter.GetComponent<MeshRenderer>(); if (r == null || !r.enabled) continue;
                    var matrix = Matrix4x4.Rotate(rotation) * root.transform.worldToLocalMatrix * filter.transform.localToWorldMatrix;
                    for (int i = 0; i < filter.sharedMesh.subMeshCount; i++)
                        preview.DrawMesh(filter.sharedMesh, matrix, r.sharedMaterials[Math.Min(i, r.sharedMaterials.Length - 1)], i);
                }
                preview.Render(true);
                var texture = preview.EndPreview();
                var previous = RenderTexture.active;
                var rt = RenderTexture.GetTemporary(1200, 900, 0, RenderTextureFormat.ARGB32);
                Graphics.Blit(texture, rt); RenderTexture.active = rt;
                var image = new Texture2D(1200, 900, TextureFormat.RGB24, false);
                image.ReadPixels(new Rect(0, 0, 1200, 900), 0, 0); image.Apply();
                File.WriteAllBytes(destination, image.EncodeToPNG());
                UnityEngine.Object.DestroyImmediate(image);
                RenderTexture.active = previous; RenderTexture.ReleaseTemporary(rt);
                return destination;
            }
            finally { preview.Cleanup(); }
        }
    }
}
