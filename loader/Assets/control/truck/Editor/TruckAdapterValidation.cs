using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using AGXUnity;
using UnityEngine;

namespace TruckControl.Editor
{
    /// <summary>Actual AGX actuator checks. Stop the ROS launch before invoking Run.</summary>
    public static class TruckAdapterValidation
    {
        [Serializable] class Result { public string name, detail; public bool passed; }
        [Serializable] class Report { public bool passed; public Result[] checks; public VehicleState final_state; }

        public static string Run()
        {
            if(!Application.isPlaying)throw new InvalidOperationException("Enter the validation scene Play Mode first.");
            var bridge=UnityEngine.Object.FindObjectOfType<TruckUnityBridge>();
            if(!bridge.ManualStepping || bridge.NetworkStatus=="connected")
                throw new InvalidOperationException("Stop ROS and use manual-stepping validation mode.");
            var vehicle=bridge.Vehicles.First(v=>v.VehicleId=="truck_1");
            var sim=Simulation.Instance;
            var results=new List<Result>();
            Action<string,bool,string> check=(name,passed,detail)=>results.Add(new Result{name=name,passed=passed,detail=detail});
            Action<double,double,bool,bool,int> advance=(speed,bed,brake,authorized,steps)=>{
                for(int i=0;i<steps;i++){
                    if(i%5==0)vehicle.Accept(Command(vehicle,sim,speed,bed,brake,authorized));
                    sim.DoStep();
                }
            };
            advance(0,0,true,false,100);
            advance(.2,0,false,false,150);
            check("forward_speed_feedback",vehicle.Speed>.1f,"Measured speed="+vehicle.Speed);
            int oldGear=vehicle.Physics.Gear;
            vehicle.Accept(Command(vehicle,sim,-.15,0,false,false));
            sim.DoStep();
            check("no_shift_while_moving",vehicle.Physics.Gear==oldGear && vehicle.Physics.Brake,
                "Gear="+vehicle.Physics.Gear+", brake="+vehicle.Physics.Brake);
            float dwell=0;
            for(int i=0;i<150 && vehicle.Physics.Gear!=0;i++){
                if(i%5==0)vehicle.Accept(Command(vehicle,sim,-.15,0,false,false));
                sim.DoStep();
                if(vehicle.Physics.Gear==0)dwell=(float)typeof(TruckVehicleAdapter)
                    .GetField("stoppedFor",BindingFlags.Instance|BindingFlags.NonPublic).GetValue(vehicle);
            }
            check("stopped_before_reverse",vehicle.Physics.Gear==0 && Mathf.Abs(vehicle.Speed)<.02f && dwell>=vehicle.StopDwell-1e-5f,
                "Speed="+vehicle.Speed+", stopped dwell="+dwell);
            advance(0,0,true,false,50);
            advance(.2,0,false,false,150);
            double simulatedAge=sim.Native.getTimeStamp();
            // The simulation clock remains still during this wait: this isolates the wall-clock watchdog.
            Thread.Sleep(350);
            sim.DoStep();
            check("wall_clock_watchdog",vehicle.Watchdog && vehicle.Physics.Brake && vehicle.Physics.Drive==0,
                "Simulation advanced only "+(sim.Native.getTimeStamp()-simulatedAge)+" s during the watchdog probe.");
            for(int i=0;i<50;i++)sim.DoStep();
            check("watchdog_stops_vehicle",Mathf.Abs(vehicle.Speed)<.02f,"Measured speed="+vehicle.Speed);
            var stale=Command(vehicle,sim,.2,0,false,false);
            stale.issued_at-=1;stale.valid_until=sim.Native.getTimeStamp()-.01;
            vehicle.Accept(stale);sim.DoStep();
            check("expired_command_rejected",vehicle.Watchdog && vehicle.Physics.Brake,vehicle.Interlock);
            vehicle.Accept(Command(vehicle,sim,0,50*Mathf.Deg2Rad,false,false));sim.DoStep();
            check("tipping_requires_brake_and_grant",vehicle.Physics.Tip==0 && vehicle.Physics.Brake &&
                vehicle.Physics.BedHinge.GetCurrentAngle()<2*Mathf.Deg2Rad,vehicle.Interlock);
            advance(0,5*Mathf.Deg2Rad,true,true,200);
            check("bed_position_feedback",vehicle.Physics.BedHinge.GetCurrentAngle()>2*Mathf.Deg2Rad,
                "Bed degrees="+vehicle.Physics.BedHinge.GetCurrentAngle()*Mathf.Rad2Deg);
            vehicle.Accept(Command(vehicle,sim,.1,vehicle.Physics.BedHinge.GetCurrentAngle(),false,false));sim.DoStep();
            check("raised_bed_blocks_driving",vehicle.Physics.Brake && vehicle.Physics.Drive==0,vehicle.Interlock);
            advance(0,0,true,false,200);
            check("bed_returns_down",vehicle.Physics.BedHinge.GetCurrentAngle()<2*Mathf.Deg2Rad,
                "Bed degrees="+vehicle.Physics.BedHinge.GetCurrentAngle()*Mathf.Rad2Deg);
            bool rateValid=true;
            for(int i=0;i<100;i++){
                var command=Command(vehicle,sim,0,0,true,false);command.steering=100;
                vehicle.Accept(command);
                float before=vehicle.Physics.SteeringAngleRadians;
                sim.DoStep();
                rateValid &= Mathf.Abs(vehicle.Physics.SteeringAngleRadians-before)<=vehicle.Physics.SteeringRate*sim.TimeStep+1e-5;
            }
            check("steering_rate_limit",rateValid,"Maximum rate="+vehicle.Physics.SteeringRate+" rad/s");
            check("steering_angle_limit",System.Math.Abs(vehicle.ReadState().steering)<=25*Mathf.Deg2Rad+.01,
                "Measured steering="+vehicle.ReadState().steering);
            advance(0,0,true,false,100);
            vehicle.Accept(Command(vehicle,sim,.1,0,false,false));sim.DoStep();
            vehicle.Physics.enabled=false;
            check("disabled_controller_forces_brake",vehicle.Physics.Brake && vehicle.Physics.Drive==0,
                "Disabled controller must not invoke the autonomous command hook.");
            vehicle.Physics.enabled=true;
            advance(0,0,true,false,100);
            vehicle.enabled=false;
            check("disabled_adapter_stops",vehicle.Physics.Brake && vehicle.Physics.Drive==0,"Adapter disabled.");
            vehicle.enabled=true;
            advance(.1,0,false,false,150);
            check("reenabled_adapter_resubscribes",vehicle.Speed>.05f,"Measured speed="+vehicle.Speed);
            advance(0,0,true,false,100);
            var state=vehicle.ReadState();
            if(state.payload_mass<.5){
                var panel=bridge.GetComponent<TruckOperatorPanel>();
                check("empty_truck_cannot_confirm_loaded",!panel.ConfirmLoaded(vehicle.VehicleId),"Mass="+state.payload_mass);
            }
            check("no_obstacle_contact",vehicle.ObstacleContacts==0,"Contacts="+vehicle.ObstacleContacts);
            var report=new Report{passed=results.All(r=>r.passed),checks=results.ToArray(),final_state=vehicle.ReadState()};
            string path=Path.Combine(Application.dataPath,"control/truck/Validation/adapter_checks.json");
            File.WriteAllText(path,JsonUtility.ToJson(report,true));
            bridge.Publish();
            return path;
        }

        static TruckCommand Command(TruckVehicleAdapter vehicle,Simulation sim,double speed,double bed,bool brake,bool authorized)
        {
            double now=sim.Native.getTimeStamp();
            return new TruckCommand{id=vehicle.VehicleId,task="adapter_validation",speed=speed,steering=0,
                bed_angle=bed,brake=brake,dump_authorized=authorized,issued_at=now,valid_until=now+.3};
        }
    }
}
