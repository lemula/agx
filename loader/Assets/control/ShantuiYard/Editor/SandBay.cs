using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    public static partial class SandTrial
    {
        static TerrainLayer SurfaceLayer(string name, Color tint, bool sand)
        {
            const int size=256;
            var t=Asset(name+" texture",()=>new Texture2D(size,size,TextureFormat.RGBA32,true));
            var pixels=new Color32[size*size];
            var noise=new System.Random(sand ? 830 : 425);
            for(int y=0;y<size;y++) for(int x=0;x<size;x++) {
                float u=x/(float)size, v=y/(float)size;
                float p=Mathf.PerlinNoise(u*5,v*5);
                float detail=(float)noise.NextDouble()-.5f;
                float value=1f+(p-.5f)*.13f+detail*(sand ? .38f : .13f);
                if(!sand && (x==0 || y==0)) value*=.68f;
                var color=tint*value;
                color.a=1;
                pixels[y*size+x]=color;
            }
            t.wrapMode=TextureWrapMode.Repeat;
            t.anisoLevel=4;
            t.SetPixels32(pixels);
            t.Apply();
            var layer=Asset(name,()=>new TerrainLayer());
            layer.diffuseTexture=t;
            layer.tileSize=Vector2.one*(sand ? 1.8f : 3.2f);
            layer.smoothness=.06f;
            return layer;
        }

        // This painted apron is visual only. AGX still owns the original heightfield.
        static void SurfaceLayers(TerrainData data)
        {
            data.terrainLayers=new[]{
                SurfaceLayer("Concrete apron",new Color(.55f,.57f,.58f),false),
                SurfaceLayer("Loose sand",new Color(.81f,.618f,.363f),true)
            };
            const int size=256;
            data.alphamapResolution=size;
            var alpha=new float[size,size,2];
            for(int z=0;z<size;z++) for(int x=0;x<size;x++) {
                float u=(x+.5f)*.1f-12.8f,v=(z+.5f)*.1f-12.8f;
                float d=Mathf.Min(4.6f-Mathf.Abs(u),Mathf.Min(v-2.2f,11.6f-v));
                float slope=Mathf.SmoothStep(0,1,Mathf.InverseLerp(-.65f,.09f,d+.24f*(Mathf.PerlinNoise(x*.32f,z*.32f)-.5f)));
                alpha[z,x,0]=1-slope;
                alpha[z,x,1]=slope;
            }
            data.SetAlphamaps(0,0,alpha);
        }

        static void MakeBay()
        {
            var bay=new GameObject("S02 | Concrete storage bay").transform;
            var concrete=Paint("Cast concrete",new Color(.61f,.62f,.60f));
            var steel=Paint("Steel trim",new Color(.17f,.23f,.27f));
            var amber=Paint("Safety yellow",new Color(1,.70f,.085f));
            var blue=Paint("Bay blue",new Color(.025f,.25f,.36f));
            var siding=Paint("Warehouse cladding",new Color(.49f,.56f,.61f));

            void Part(string name,Vector3 center,Vector3 size,Material mat,bool solid=false)
            {
                var go=GameObject.CreatePrimitive(PrimitiveType.Cube);
                Object.DestroyImmediate(go.GetComponent<Collider>());
                go.name=name;
                go.GetComponent<Renderer>().sharedMaterial=mat;
                go.transform.SetParent(bay,false);
                go.transform.position=center;
                go.transform.localScale=size;
                // Use a separate unit-scale transform for explicit AGX half extents.
                if(solid) {
                    var b=new GameObject(name+" | collision");
                    b.transform.SetParent(bay,false);
                    b.transform.position=center;
                    b.AddComponent<AGXUnity.Collide.Box>().HalfExtents=size*.5f;
                }
            }

            foreach(int side in new[]{-1,1}) {
                float x=side*6.15f;
                Part("Divider",new Vector3(x,1.25f,6.25f),new Vector3(.3f,2.5f,12.5f),concrete,true);
                Part("Top stripe",new Vector3(x,2.32f,6.24f),new Vector3(.313f,.095f,12.5f),amber);
                for(int j=0;j<12;j++)
                    Part("Impact bands",new Vector3(x,.102f+j*.202f,-.009f),new Vector3(.303f,.202f,.02f),j%2==0?steel:amber);
                Part("Approach marking",new Vector3(side*2.35f,.013f,-4.25f),new Vector3(.085f,.01f,10),amber);
            }
            Part("End wall",new Vector3(0,1.25f,12.65f),new Vector3(12.6f,2.5f,.30f),concrete,true);
            // Higher cladding is on the far side only, leaving a cutaway for the trial camera.
            Part("Side cladding",new Vector3(-6.2f,4.45f,0),new Vector3(.12f,4,25.6f),siding);
            Part("End cladding",new Vector3(0,4.45f,12.72f),new Vector3(12.5f,4,.12f),siding);
            Part("Apron wall",new Vector3(-6.2f,1.25f,-6.4f),new Vector3(.12f,2.5f,12.8f),concrete,true);
            for(int i=-3;i<=3;i++) {
                Part("Post",new Vector3(-6.055f,4.5f,i*4),new Vector3(.18f,4,.17f),steel);
                if(i<0) Part("Post base",new Vector3(-6.075f,1.25f,i*4),new Vector3(.18f,2.5f,.17f),steel);
            }
            foreach(float y in new[]{2.51f,4.9f,6.45f})
                Part("Purlin",new Vector3(-6.02f,y,0),new Vector3(.15f,.095f,25.6f),steel);
            Part("Station panel",new Vector3(-5.94f,3.55f,2),new Vector3(.10f,1.45f,3.05f),blue);
            var label=new GameObject("Bay ID").AddComponent<TextMesh>();
            label.transform.SetParent(bay,false);
            label.transform.SetPositionAndRotation(new Vector3(-5.87f,3.55f,2),Quaternion.Euler(0,-90,0));
            label.font=Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            label.GetComponent<MeshRenderer>().sharedMaterial=label.font.material;
            label.anchor=TextAnchor.MiddleCenter;
            label.alignment=TextAlignment.Center;
            label.fontSize=88;
            label.characterSize=.073f;
            label.color=Color.white;
            label.text="S02";
        }

        sealed class TrialCapture
        {
            int frame;
            public void Sample(SandMission mission)
            {
                var c=mission.Controller;
                if(c==null || c.Cycle!=1 || frame>=3) return;
                if(frame==0 && c.Phase==Stage.Approach ||
                   frame==1 && c.Phase==Stage.Fill && c.Advance>.75f ||
                   frame==2 && c.Phase==Stage.Weigh && c.TimeInPhase>.6f) {
                    string suffix=new[]{"approach","cut","weigh"}[frame++];
                    Save(Camera.main,mission.Shovel.CuttingEdge.Center,suffix);
                }
            }

            static void Save(Camera camera,Vector3 lip,string suffix)
            {
                if(SystemInfo.graphicsDeviceType==UnityEngine.Rendering.GraphicsDeviceType.Null)
                    throw new InvalidOperationException("SHANTUI_CAPTURE needs a graphics device. Omit -nographics.");
                var original=camera.targetTexture;
                var active=RenderTexture.active;
                var pos=camera.transform.position;
                var rot=camera.transform.rotation;
                var temp=RenderTexture.GetTemporary(1600,900,24);
                var img=new Texture2D(temp.width,temp.height,TextureFormat.RGB24,false);
                try {
                    // Turn towards the bucket opening for the measurement snapshot.
                    if(suffix=="weigh") {
                        camera.transform.position=lip+new Vector3(6.4f,3.75f,3.15f);
                        camera.transform.LookAt(lip+new Vector3(0,.15f,-1.56f));
                    }
                    camera.targetTexture=temp;
                    camera.Render();
                    RenderTexture.active=temp;
                    img.ReadPixels(new Rect(0,0,temp.width,temp.height),0,0);
                    img.Apply();
                    string stem=Environment.GetEnvironmentVariable("SHANTUI_OUTPUT")??"Library/ShantuiYard/scoop";
                    File.WriteAllBytes(stem+"_"+suffix+".png",img.EncodeToPNG());
                } finally {
                    camera.targetTexture=original;
                    camera.transform.SetPositionAndRotation(pos,rot);
                    RenderTexture.active=active;
                    RenderTexture.ReleaseTemporary(temp);
                    Object.DestroyImmediate(img);
                }
            }
        }
    }
}
