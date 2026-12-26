using AGXUnity;
using UnityEditor;
using UnityEngine;
using static ShantuiYard.HopperScale;

namespace ShantuiYard.Editor
{
    public static class HopperBuilder
    {
        const string Folder = "Assets/control/ShantuiYard/Materials/";

        static Material Paint(string name, Color color)
        {
            var path = Folder + "H03 " + name + ".asset";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!material) {
                material = new Material(Shader.Find("Standard")) { color = color, enableInstancing = true };
                material.SetFloat("_Glossiness", .26f);
                AssetDatabase.CreateAsset(material, path);
            }
            return material;
        }

        public static HopperScale Build(Vector3 origin, bool existingRockShell = false)
        {
            // H04's shell, sign and scan surfaces are already baked into IndoorHall.Line.
            // Only its five AGX panels, platform and independent world joint are missing.
            string station = existingRockShell ? "H04" : "H03";
            var root = new GameObject(existingRockShell ? "H04 | Crushed rock receiving hopper" :
                                                        "H03 | Dry sand receiving hopper");
            root.transform.position = origin;
            var scale = root.AddComponent<HopperScale>();
            var bin = new GameObject("Load platform");
            bin.transform.SetParent(root.transform, false);
            bin.AddComponent<RigidBody>();
            var steel = Paint("Steel", new Color(.25f,.32f,.36f));
            var dark = Paint("Frame", new Color(.075f,.105f,.13f));
            var red = Paint("Rim", new Color(.82f,.12f,.065f));
            var yellow = Paint("Yellow", new Color(1,.69f,.04f));

            void Part(string name, Vector3 pos, Vector3 size, Material paint, bool solid = false)
            {
                if (!existingRockShell) {
                    var visual = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    Object.DestroyImmediate(visual.GetComponent<Collider>());
                    visual.name = name;
                    visual.transform.SetParent(bin.transform, false);
                    visual.transform.localPosition = pos;
                    visual.transform.localScale = size;
                    visual.GetComponent<Renderer>().sharedMaterial = paint;
                }
                if (!solid) return;
                var shape = new GameObject(name + " | AGX");
                shape.transform.SetParent(bin.transform, false);
                shape.transform.localPosition = pos;
                shape.AddComponent<AGXUnity.Collide.Box>().HalfExtents = size * .5f;
            }

            const float length = Depth + 2 * Wall, span = Width + 2 * Wall;
            const float mid = length / 2, h = Rim - Floor, y = Floor + h / 2;
            Part("Closed base", new Vector3(mid, Floor - .06f, 0), new Vector3(length,.12f,span), dark, true);
            foreach (int sign in new[]{ -1, 1 }) {
                float x = mid + sign * (Depth + Wall) / 2;
                float z = sign * (Width + Wall) / 2;
                Part("End wall", new Vector3(x,y,0), new Vector3(Wall,h,span), steel, true);
                Part("Side wall", new Vector3(mid,y,z), new Vector3(Depth,h,Wall), steel, true);
                Part("End rim", new Vector3(x,Rim-.08f,0), new Vector3(Wall+.008f,.16f,span), red);
                Part("Side rim", new Vector3(mid,Rim-.08f,z), new Vector3(Depth,.16f,Wall+.008f), red);
                for (int i=0; i<=4; i++)
                    Part("Stiffener", new Vector3(.1f + i*.8f,y-.08f,z+sign*.065f), new Vector3(.08f,h-.16f,.04f), dark);
                foreach (var end in new[] { .16f, length-.16f })
                    Part("Support pad", new Vector3(end,.06f,z-sign*.12f), new Vector3(.25f,.12f,.25f), dark);
            }
            for (int i=0; i<20; i++)
                Part("Warning band", new Vector3(-.005f,.39f,(i-9.5f)*.21f), new Vector3(.012f,.17f,.21f), i%2==0 ? yellow : dark);
            if (!existingRockShell) {
                var id = new GameObject("Hopper ID").AddComponent<TextMesh>();
                id.transform.SetParent(bin.transform, false);
                id.transform.localPosition = new Vector3(-.015f,.87f,0);
                id.transform.localRotation = Quaternion.Euler(0,90,0);
                id.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
                id.GetComponent<MeshRenderer>().sharedMaterial = id.font.material;
                id.alignment = TextAlignment.Center;
                id.anchor = TextAnchor.MiddleCenter;
                id.fontSize = 80;
                id.characterSize = .07f;
                id.text = station;
            }

            // The lock carries all six components of the support reaction. Support pads
            // are decorative to avoid a second load path through the terrain.
            var pivot = origin + new Vector3(mid,Floor,0);
            var joint = Constraint.Create(ConstraintType.LockJoint,
                ConstraintFrame.CreateWorld(bin,pivot,Quaternion.identity),
                ConstraintFrame.CreateWorld(null,pivot,Quaternion.identity));
            joint.name = station + " | Weighing support";
            joint.transform.SetParent(root.transform, true);
            joint.SetCompliance(1e-10f);
            joint.SetDamping(.05f);
            scale.Support = joint;
            return scale;
        }
    }
}
