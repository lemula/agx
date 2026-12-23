using System;
using System.IO;
using AGXUnity;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object=UnityEngine.Object;

namespace ShantuiYard.Editor
{
    [InitializeOnLoad]
    public static class YardTrial
    {
        const string Root="Assets/control/ShantuiYard/";
        const string Scene=Root+"Scenes/ShantuiYardDemo.unity";
        const string Active="ShantuiYard.HaulBatch";
        static YardTrial()=>EditorApplication.playModeStateChanged+=OnState;

        [MenuItem("Tools/Shantui Yard/Open ROS 2 haul")]
        public static void Open() {
            if(!EditorApplication.isPlaying && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(Scene);
        }

        [MenuItem("Tools/Shantui Yard/Rebuild ROS 2 haul")]
        public static void Build() {
            if(EditorApplication.isPlaying || (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())) return;
            var scene=EditorSceneManager.OpenScene(Root+"Scenes/ShantuiDrySand.unity");
            var source=Object.FindObjectOfType<SandMission>();
            var job=source.gameObject.AddComponent<YardDriver>();
            job.name="S02 to H03 | ROS 2 driver";
            job.Drive=source.Drive;
            job.Terrain=source.Sand;
            job.Surface=source.Surface;
            job.Shovel=source.Shovel;
            job.Heel=source.LipBottom;
            job.Contacts=source.Contacts;
            job.Bay=GameObject.Find("S02 | Concrete storage bay").transform;
            Object.DestroyImmediate(source);
            // Enlarge a separate heightfield without changing the 10 cm sand grid or the source.
            var old=job.Surface.terrainData;
            var path=Root+"Materials/Haul bed.asset";
            var data=AssetDatabase.LoadAssetAtPath<TerrainData>(path);
            if(!data) {data=new TerrainData(); AssetDatabase.CreateAsset(data,path);}
            data.heightmapResolution=513;
            data.size=new Vector3(51.2f,4,51.2f);
            data.SetHeights(0,0,new float[513,513]);
            data.SetHeights(128,128,old.GetHeights(0,0,257,257));
            data.terrainLayers=old.terrainLayers;
            data.alphamapResolution=512;
            data.SetAlphamaps(128,128,old.GetAlphamaps(0,0,256,256));
            EditorUtility.SetDirty(data);
            job.Surface.terrainData=data;
            job.Surface.GetComponent<Terrain>().terrainData=data;
            job.Surface.transform.position=new Vector3(-25.6f,0,-25.6f);
            job.Hopper=HopperBuilder.Build(new Vector3(12.8f,0,-7.8f));
            var cam=Camera.main;
            cam.transform.position=new Vector3(17,19,-24);
            cam.transform.LookAt(new Vector3(4,0,-4));
            cam.fieldOfView=51;
            AssetDatabase.SaveAssets();
            if(!EditorSceneManager.SaveScene(scene,Scene)) throw new IOException(Scene);
        }

        public static void Run() {
            if(!Application.isBatchMode) throw new InvalidOperationException("Batch only");
            if(Environment.GetEnvironmentVariable("YARD_INDOOR")=="1") {
                if(!File.Exists(IndoorBuilder.Scene)||Environment.GetEnvironmentVariable("YARD_BUILD")=="1")
                    IndoorBuilder.Build();
                else EditorSceneManager.OpenScene(IndoorBuilder.Scene);
            }
            else if(!File.Exists(Scene)||Environment.GetEnvironmentVariable("YARD_BUILD")=="1") Build();
            else EditorSceneManager.OpenScene(Scene);
            SessionState.SetBool(Active,true);
            Application.runInBackground=true;
            EditorApplication.isPlaying=true;
        }

        static void Capture(YardDriver job,string label) {
            var camera=Camera.main;
            var active=RenderTexture.active;
            var target=camera.targetTexture;
            var texture=RenderTexture.GetTemporary(1440,810,24);
            var image=new Texture2D(1440,810,TextureFormat.RGB24,false);
            try {
                job.Frame();
                camera.targetTexture=texture;
                camera.Render();
                RenderTexture.active=texture;
                image.ReadPixels(new Rect(0,0,1440,810),0,0);
                image.Apply();
                File.WriteAllBytes(job.Output+"_"+label+".png",image.EncodeToPNG());
            } finally {
                RenderTexture.active=active;
                camera.targetTexture=target;
                RenderTexture.ReleaseTemporary(texture);
                Object.DestroyImmediate(image);
            }
        }

        // Keep simulating after the controller latches hold. Never feed test geometry to ROS.
        static void CheckBraking(YardDriver job, Simulation sim, bool capture)
        {
            using(var log=new StreamWriter(job.Output+"_braking.csv")) {
                log.WriteLine("tick,speed_mps,pallet_x,lip_z,gap_z_m");
                for(int i=0;i<130;i++) {
                    job.Rig.MovePallet(job.Tick+i);
                    sim.DoStep();
                    var a=job.Rig.TestCrate;
                    float z=job.Shovel.CuttingEdge.Center.z;
                    float gap=a.position.z-.5f*a.lossyScale.z-z;
                    log.WriteLine(FormattableString.Invariant($"{job.Tick+i},{job.Drive.Speed:F5},{a.position.x:F4},{z:F4},{gap:F4}"));
                }
            }
            if(capture) Capture(job,"braked");
        }

        // Separate fixture test after the negative braking trial has ended.
        // The ROS controller stays latched off. Only the test pallet moves.
        static bool CheckPalletContact(YardDriver job, Simulation sim)
        {
            var rig=job.Rig;
            if(job.Stage!="Fault" || !rig.TrafficReady || rig.TrafficHits!=0 ||
               Mathf.Abs(job.Drive.Speed)>=.025f || Mathf.Abs(rig.TrafficPosition.x)>.01f)
                return false;
            float peak=0;
            bool Measure(ref ContactData c) {
                if(c.Component1 && c.Component2 &&
                   (c.Component1.transform.IsChildOf(job.Drive.transform) ||
                    c.Component2.transform.IsChildOf(job.Drive.transform)))
                    peak=Mathf.Max(peak,c.TotalNormalForce.magnitude);
                return false;
            }
            var pallet=rig.TestCrate.GetComponent<RigidBody>();
            sim.ContactCallbacks.OnForce(Measure,rig.TestCrate.GetComponent<AGXUnity.Collide.Box>());
            try {
                using(var log=new StreamWriter(job.Output+"_contact.csv")) {
                    log.WriteLine("step,pallet_z,lip_z,speed_mps,traffic_hits,peak_normal_n");
                    for(int i=0;i<400 && rig.TrafficHits==0;i++) {
                        pallet.LinearVelocity=Vector3.back*.30f;
                        sim.DoStep();
                        log.WriteLine(FormattableString.Invariant($"{i},{rig.TrafficPosition.z:F5},{job.Shovel.CuttingEdge.Center.z:F5},{job.Drive.Speed:F5},{rig.TrafficHits},{peak:F3}"));
                    }
                }
            } finally {
                pallet.LinearVelocity=Vector3.zero;
                sim.ContactCallbacks.Remove(Measure);
            }
            Debug.Log($"Pallet contact test count={rig.TrafficHits}, peak={peak} N");
            return rig.TrafficHits>0 && peak>0;
        }

        static void OnState(PlayModeStateChange state) {
            if(state!=PlayModeStateChange.EnteredPlayMode || !SessionState.GetBool(Active,false)) return;
            SessionState.EraseBool(Active);
            EditorApplication.delayCall+=()=>{
                var job=Object.FindObjectOfType<YardDriver>();
                var sim=Simulation.Instance;
                sim.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
                int steps=0;
                bool capture=Environment.GetEnvironmentVariable("YARD_CAPTURE")=="1";
                bool probe=Environment.GetEnvironmentVariable("YARD_PROBE")=="1";
                int tips=0;
                bool capturedDetour=false;
                string previous=null;
                EditorApplication.CallbackFunction run=null;
                run=()=>{
                    try {
                        for(int i=0;i<40&&!job.Done;i++) {
                            sim.DoStep();
                            steps++;
                            if(probe && steps==31) {
                                var rig=job.Rig;
                                bool passed=!job.Done && rig && rig.TrafficReady && rig.ProbeContacts>0 &&
                                    rig.ProbePeakN>0 && rig.ProbeVelocity> -1.8f && rig.TrafficHits==0;
                                if(rig) Debug.Log($"Pallet probe passed={passed}, contacts={rig.ProbeContacts}, peak={rig.ProbePeakN} N, vx={rig.ProbeVelocity} m/s");
                                EditorApplication.update-=run;
                                EditorApplication.Exit(passed?0:1);
                                return;
                            }
                            if(!capture) continue;
                            if(job.Stage!=previous && job.Stage=="Tip") tips++;
                            previous=job.Stage;
                            if(job.Stage=="Tip" && job.Drive.Bucket.Position<-.119f && !File.Exists(job.Output+"_tip"+tips+".png"))
                                Capture(job,"tip"+tips);
                            if(steps==10 && job.Rig) {
                                job.FollowCamera=false;
                                Capture(job,"hall");
                                job.FollowCamera=true;
                            }
                            if(steps==2100) Capture(job,"loaded");
                            if(!job.Detouring) capturedDetour=false;
                            if(!capturedDetour && job.Detouring && job.Stage=="EnterDock") {
                                capturedDetour=true;
                                job.FollowCamera=false;
                                Capture(job,"detour"+(tips+1));
                                job.FollowCamera=true;
                            }
                            if(job.Done && !job.Success) Capture(job,"stop");
                            if(job.Success) Capture(job,"parked");
                        }
                        if(!job.Done && steps<42000) return;
                        EditorApplication.update-=run;
                        if(job.Done && !job.Success && job.Rig && job.Rig.BlockRoute) {
                            CheckBraking(job,sim,capture);
                            if(Environment.GetEnvironmentVariable("YARD_CONTACT")=="1") {
                                EditorApplication.Exit(CheckPalletContact(job,sim)?0:1);
                                return;
                            }
                        }
                        EditorApplication.Exit(job.Success?0:1);
                    } catch(System.Exception e) {
                        Debug.LogException(e);
                        EditorApplication.update-=run;
                        EditorApplication.Exit(2);
                    }
                };
                EditorApplication.update+=run;
            };
        }
    }
}
