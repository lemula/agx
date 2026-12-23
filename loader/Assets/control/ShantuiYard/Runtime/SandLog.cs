using AGXUnity.Utils;
using UnityEngine;
using System;
using System.IO;
using System.Collections.Generic;

namespace ShantuiYard
{
    // Independent evaluator. Native mass/particles are never fed back to the controller.
    public sealed class SandLog:IDisposable
    {
        [Serializable] public class Pass
        {
            public int cycle;
            public float startKg,scanRangeM,contactZ,peakAdvanceM,reverseM,estimateKg,stableMinKg=1e6f,
                         stableMaxKg,meanKg,insideShellKg,peakBoomKN,peakSlip,minLipM=5,peakMismatchMm,seconds;
            public int samples;
            public bool accepted;
        }
        [Serializable] public class Summary
        {
            public bool success;
            public string reason;
            public int requested, lpvSolves;
            public string sensor,planner,tracker,law;
            public float duration;
            public List<Pass> scoops=new List<Pass>();
        }
        readonly Matrix4x4 cad;
        readonly LpvTracker lpv;
        readonly string file;
        readonly StreamWriter trace;
        readonly Summary metrics=new Summary();
        Pass pass;
        float started;
        public string Failure=>metrics.reason;

        public SandLog(string stem, Matrix4x4 bucketToCad, ISandSensor sensor, ILanePlanner planner, ITravelTracker tracker, IFillLaw law)
        {
            cad=bucketToCad;
            lpv=tracker as LpvTracker;
            metrics.sensor=sensor.GetType().Name;
            metrics.planner=planner.GetType().Name;
            metrics.tracker=tracker.GetType().Name;
            metrics.law=law.GetType().Name;
            file=Path.GetFullPath(stem);
            Directory.CreateDirectory(Path.GetDirectoryName(file));
            trace=new StreamWriter(file+".csv"){ AutoFlush=true };
            trace.WriteLine("t_s,cycle,stage,edge_x_m,edge_y_m,edge_z_m,heel_m,v_mps,wheel_mps,cmd_mps,slip,advance_m,lift_m,curl_m,left_N,right_N,curl_N,resistance,estimate_kg,inner_kg,particles,solid_kg,exit_m,split_mm,yaw_rad,cross_m,rate_cmd_radps");
        }

        // Interior cross-section in imported CAD coordinates, excluding the heaped cap.
        static readonly Vector2[] hull={new Vector2(2.82f,.10f),new Vector2(2.93f,-.14f),new Vector2(3.02f,-.18f),
            new Vector2(3.61f,-.075f),new Vector2(3.03f,.68f),new Vector2(2.82f,.39f)};
        static bool Inside(Vector3 p)
        {
            if(Mathf.Abs(p.x+.047f)>1.08f) return false;
            var q=new Vector2(p.z-.01482f*p.x,p.y);
            for(int i=0;i<hull.Length;i++) {
                var a=hull[i];var b=hull[(i+1)%hull.Length];
                if((b.x-a.x)*(q.y-a.y)<(b.y-a.y)*(q.x-a.x)) return false;
            }
            return true;
        }

        float CheckParticles(SandMission yard)
        {
            var worldToCad=cad*yard.Shovel.transform.worldToLocalMatrix;
            var grains=yard.Sand.GetParticles();
            float mass=0;
            for(uint i=0;i<grains.size();i++) {
                var p=grains.at(i);
                if(Inside(worldToCad.MultiplyPoint3x4(p.getPosition().ToHandedVector3()))) mass+=(float)p.getMass();
            }
            return mass;
        }

        public void Record(int tick,SandMission yard,Stage from,ScoopSample m)
        {
            var c=yard.Controller;
            var edge=yard.Shovel.CuttingEdge.Center;
            var mass=(float)yard.Shovel.Native.getInnerSoilMass();
            if(pass==null || pass.cycle!=c.Cycle) {
                pass=new Pass{cycle=c.Cycle,startKg=mass};
                started=c.Elapsed;
                metrics.scoops.Add(pass);
            }
            pass.peakMismatchMm=Mathf.Max(pass.peakMismatchMm,1000*Mathf.Abs(m.LiftSplit));
            pass.minLipM=Mathf.Min(pass.minLipM,edge.y);
            pass.peakAdvanceM=Mathf.Max(pass.peakAdvanceM,c.Advance);
            pass.peakBoomKN=Mathf.Max(pass.peakBoomKN,.001f*(m.LeftN+m.RightN));
            if(from==Stage.Cut || from==Stage.Fill) pass.peakSlip=Mathf.Max(pass.peakSlip,c.Slip);
            if(from==Stage.Scan) {pass.scanRangeM=c.ScanDistance;pass.startKg=mass;}
            if(from==Stage.Probe && c.Phase==Stage.Cut) pass.contactZ=edge.z;
            if(from==Stage.Weigh && c.WeighTicks==0) {
                pass.samples=0;
                pass.meanKg=pass.stableMaxKg=0;
                pass.stableMinKg=1e6f;
            }
            if(from==Stage.Weigh && c.WeighTicks>0) {
                pass.samples++;
                pass.meanKg+=(mass-pass.meanKg)/pass.samples;
                pass.stableMinKg=Mathf.Min(pass.stableMinKg,mass);
                pass.stableMaxKg=Mathf.Max(pass.stableMaxKg,mass);
                if(c.WeighTicks==100) {
                    pass.seconds=c.Elapsed-started;
                    pass.estimateKg=c.EstimatedKg;
                    pass.reverseM=c.ExitDistance;
                    pass.insideShellKg=CheckParticles(yard);
                    pass.accepted=pass.startKg<10 && pass.samples==100 && pass.stableMinKg>=ScoopController.MinimumKg &&
                        pass.stableMaxKg-pass.stableMinKg<.05f*pass.meanKg && pass.reverseM>=1.7f &&
                        pass.insideShellKg>.4f*pass.meanKg && Mathf.Abs(pass.meanKg-pass.estimateKg)<.20f*pass.meanKg;
                    Debug.Log("Sand result "+JsonUtility.ToJson(pass));
                }
            }
            if(tick%5==0||from!=c.Phase)
                trace.WriteLine(FormattableString.Invariant($"{c.Elapsed:F2},{c.Cycle},{c.Phase},{edge.x:F4},{edge.y:F4},{edge.z:F4},{m.HeelHeight:F4},{m.Speed:F4},{m.WheelSpeed:F4},{c.SpeedCommand:F4},{c.Slip:F4},{c.Advance:F4},{m.Lift:F5},{m.Curl:F5},{m.LeftN:F1},{m.RightN:F1},{m.CurlN:F1},{c.Resistance:F4},{c.EstimatedKg:F2},{mass:F2},{yard.Sand.GetParticles().size()},{yard.Sand.Native.calculateTotalSolidMass():F2},{c.ExitDistance:F4},{m.LiftSplit*1000:F4},{m.Yaw:F5},{m.CrossTrack:F4},{c.SteeringCommand:F4}"));
        }
        public bool Finish(ScoopController c,int requested)
        {
            metrics.requested=requested;
            metrics.lpvSolves=lpv?.Solves??0;
            metrics.duration=c.Elapsed;
            metrics.success=c.Phase==Stage.Complete && metrics.scoops.Count==requested && metrics.scoops.TrueForAll(p=>p.accepted);
            metrics.reason=metrics.success?"Passed":c.Fault.Length>0?c.Fault:"Mass or stability check failed";
            File.WriteAllText(file+".json",JsonUtility.ToJson(metrics,true));
            Dispose();
            return metrics.success;
        }
        public void Dispose()=>trace.Dispose();
    }
}
