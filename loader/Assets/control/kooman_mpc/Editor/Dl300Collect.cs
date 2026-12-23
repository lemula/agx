using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object=UnityEngine.Object;
using Random=System.Random;

namespace DL300Koopman
{
    [InitializeOnLoad]
    public static class Dl300Collect
    {
        const float SampleTime=Dl300Drive.PhysicsStep*Dl300Drive.SampleTicks;
        static readonly string Output=Environment.GetEnvironmentVariable("KOOPMAN_COLLECT");
        [Serializable] sealed class Episode
        {
            public int id, gear, launchEnd, excitationEnd;
            public float dt=SampleTime;
            public float[] states, commands;
        }

        static Dl300Collect()
        {
            if (Application.isBatchMode && !string.IsNullOrEmpty(Output))
                EditorApplication.playModeStateChanged+=OnPlay;
        }

        public static void Run()
        {
            if (!Application.isBatchMode || string.IsNullOrEmpty(Output))
                throw new InvalidOperationException("Batch mode requires KOOPMAN_COLLECT to name the JSONL file");
            if (File.Exists(Output)) throw new IOException("Collection output already exists: "+Output);
            EditorSceneManager.OpenScene(KoopmanSetup.ScenePath);
            var cycle=Object.FindObjectOfType<KoopmanCycle>();
            cycle.enabled=false;
            cycle.Loader.gameObject.SetActive(false);
            cycle.Pile.gameObject.SetActive(false);
            cycle.Truck.gameObject.SetActive(false);
            var ground=GameObject.Find("Hardstand").GetComponent<AGXUnity.Collide.Box>();
            ground.HalfExtents=new Vector3(240,.25f,240);
            EditorApplication.isPlaying=true;
        }

        static int Setting(string key,int fallback)
        {
            string value=Environment.GetEnvironmentVariable(key);
            return value==null ? fallback : int.Parse(value);
        }

        static void OnPlay(PlayModeStateChange value)
        {
            if(value==PlayModeStateChange.EnteredPlayMode) EditorApplication.delayCall+=Collect;
        }

        static void Collect()
        {
            try {
                int first=Setting("KOOPMAN_FIRST",0), count=Setting("KOOPMAN_EPISODES",2000);
                if(first<0 || count<1) throw new ArgumentOutOfRangeException("Episode range");
                var cycle=Object.FindObjectOfType<KoopmanCycle>();
                var loader=Object.Instantiate(cycle.Loader);
                loader.gameObject.SetActive(true);
                foreach(var component in loader.GetComponentsInChildren<ScriptComponent>())
                    if(component.enabled) component.GetInitialized<ScriptComponent>();
                var drive=new Dl300Drive(loader);
                var bodies=loader.GetComponentsInChildren<RigidBody>();
                var pose=bodies.Select(body=>(body.transform.position,body.transform.rotation)).ToArray();
                var sim=Simulation.Instance.GetInitialized<Simulation>();
                GameObject.Find("Hardstand").GetComponent<AGXUnity.Collide.Box>().GetInitialized<AGXUnity.Collide.Box>();
                agx.agxSWIG.setNumThreads(1);
                sim.TimeStep=Dl300Drive.PhysicsStep;
                sim.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
                int rejected=0;
                using(var stream=new FileStream(Output,FileMode.CreateNew,FileAccess.Write,FileShare.Read))
                using(var writer=new StreamWriter(stream)) {
                    for(int i=first;i<first+count;i++) {
                        foreach(int gear in new[]{1,-1}) {
                            Episode episode=null;
                            for(int attempt=0;attempt<8 && episode==null;attempt++) {
                                // Reuse native shapes and drivetrain. Reset pose and velocities
                                // between trials, then settle the brakes before recording.
                                for(int k=0;k<bodies.Length;k++) {
                                    var body=bodies[k];
                                    body.transform.SetPositionAndRotation(pose[k].position,pose[k].rotation);
                                    body.SyncNativeTransform();
                                    body.LinearVelocity=Vector3.zero;
                                    body.AngularVelocity=Vector3.zero;
                                }
                                episode=Record(sim,drive,i,gear,attempt);
                                if(episode==null) rejected++;
                            }
                            if(episode==null) throw new InvalidOperationException("No valid stop-to-stop episode "+i+"/"+gear);
                            writer.WriteLine(JsonUtility.ToJson(episode));
                        }
                        writer.Flush();
                        if(i==first || (i-first+1)%20==0 || i==first+count-1)
                            Debug.Log($"DL300 collection {i-first+1}/{count} per gear, rejected {rejected}");
                    }
                }
                EditorApplication.Exit(0);
            } catch(System.Exception ex) {
                Debug.LogException(ex);
                EditorApplication.Exit(1);
            }
        }

        static Episode Record(Simulation sim,Dl300Drive drive,int id,int gear,int attempt)
        {
            var rng=new Random(unchecked(7331+104729*id+397*(gear+1)+1049*attempt));
            drive.Apply(gear,-.5f,0);
            for(int i=0;i<200;i++) sim.DoStep();
            var states=new List<float>(2200);
            var commands=new List<float>(750);
            var x=drive.Measure();
            if(Mathf.Abs(x[3])>.075f || Mathf.Abs(x[4])>.075f) {
                Debug.LogWarning($"Unsettled launch state: {string.Join(",",x)}");
                return null;
            }
            states.AddRange(x);
            void Advance(float effort,float rate)
            {
                commands.Add(effort);
                commands.Add(rate);
                drive.Apply(gear,effort,rate);
                for(int i=0;i<Dl300Drive.SampleTicks;i++) sim.DoStep();
                x=drive.Measure();
                states.AddRange(x);
            }
            float Uniform(float lo,float hi) => lo+(hi-lo)*(float)rng.NextDouble();

            float launch=Uniform(.18f,.8f);
            int launchTicks=rng.Next(14,34);
            for(int t=0;t<launchTicks;t++) Advance(launch,0);
            int excitationTicks=rng.Next(160,301);
            // Vary duty cycle to include sustained driving, coasting and repeated starts.
            float positiveProbability=Uniform(.52f,.97f);
            int elapsed=0;
            while(elapsed<excitationTicks) {
                int hold=Math.Min(excitationTicks-elapsed,rng.Next(4,17));
                float effort=rng.NextDouble()<positiveProbability ? Uniform(0,1) : Uniform(-1,0);
                float rate=Uniform(-.30f,.30f);
                for(int t=0;t<hold;t++) Advance(effort,rate);
                elapsed+=hold;
            }
            bool stopped=false;
            int still=0;
            for(int t=0;t<120;t++) {
                Advance(-.5f,0);
                still=Mathf.Abs(x[3])<.075f && Mathf.Abs(x[4])<.075f ? still+1 : 0;
                if(still<8) continue;
                stopped=true;
                break;
            }
            if(!stopped || states.Any(v=>float.IsNaN(v)||float.IsInfinity(v))) {
                Debug.LogWarning($"Episode {id}/{gear} could not stop: {string.Join(",",x)}");
                return null;
            }
            if(Enumerable.Range(0,states.Count/6).Any(i=>Mathf.Abs(states[i*6])>225 || Mathf.Abs(states[i*6+1])>225)) return null;
            float vmax=Enumerable.Range(0,states.Count/6).Max(i=>gear*states[i*6+3]);
            if(vmax<.5f) {
                Debug.LogWarning($"Episode {id}/{gear} did not reach .5 m/s (max {vmax}): {string.Join(",",x)}");
                return null;
            }
            return new Episode {
                id=id,gear=gear,launchEnd=launchTicks,excitationEnd=launchTicks+excitationTicks,
                states=states.ToArray(),commands=commands.ToArray()
            };
        }
    }
}
