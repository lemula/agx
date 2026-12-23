using UnityEngine;

namespace ShantuiYard
{
    public enum Stage { Lower, Scan, Approach, Probe, Cut, Fill, Breakout, Reverse, Weigh,
                        ReturnLift, ReturnAdvance, Tip, Recover, BackAway, Complete, Fault }

    // All distances are SI in the straight test lane. No terrain or particle access.
    public struct ScoopSample
    {
        public float Speed, WheelSpeed, Angle, CrossTrack, Yaw, Lift, Curl, LiftSplit, LeftN, RightN, CurlN;
        public float LipHeight, LipReach, HeelHeight;
        public bool ScanReady;
        public float ToeRange;
    }

    public sealed class ScoopController
    {
        public const float Dt=.01f, CutLift=-.048f, CutCurl=-.035f, CarryLift=.070f, CarryCurl=.095f;
        public const float ReturnHeight=.4f, ReturnTilt=-.14f;
        public const float MinimumKg=600;
        // Static calibration at the carry posture. Recalibrate for a different bucket or transmission.
        const float TareN=46780, NewtonPerKg=66.8f;
        readonly int requested;
        readonly IFillLaw fill;
        readonly ILanePlanner planner;
        readonly ITravelTracker tracker;
        public int WeighTicks => loadTicks;
        
        public Stage Phase {get;private set;}=Stage.Lower;
        public bool Finished => Phase==Stage.Complete || Phase==Stage.Fault;
        public string Fault {get;private set;}="";
        public int Cycle {get;private set;}=1;
        public float SpeedCommand {get;private set;}
        public float LiftCommand {get;private set;}
        public float CurlCommand {get;private set;}
        public float SteeringCommand {get;private set;}
        public float Slip {get;private set;}
        public float Resistance {get;private set;}
        public float Advance {get;private set;}
        public float EstimatedKg {get;private set;}
        public float Elapsed {get;private set;}
        public float ExitDistance => contactRear-position;
        public float ScanDistance {get;private set;}
        public float TimeInPhase => ticks*Dt;
        public float ForceN {get;private set;}
        public float TareAtCutN {get;private set;}
        int ticks,loadTicks;
        float position,lip,origin,contactLip,contactRear,toe,weightSum;
        float dwell,stall,overload,progressTime,progressAt;
        public ScoopController(int cycles,IFillLaw law,ILanePlanner route,ITravelTracker tracking)
        {
            requested=cycles;
            fill=law; planner=route; tracker=tracking;
        }

        float Travel(ScoopSample m,float remaining,float limit,float taper,float minimum)
        {
            var reference=planner.Plan(remaining,limit,taper,minimum);
            var action=tracker.Track(reference,m,ticks==1);
            if(!Finite(action.x+action.y) || action.x*remaining<0)
                throw new System.InvalidOperationException("Unsafe travel command");
            SteeringCommand=Mathf.Clamp(action.y,-.08f,.08f);
            // Interpolate the stopping envelope at 100 Hz even when the tracker holds a 5 Hz output.
            float cap=Mathf.Min(limit,Mathf.Abs(reference.Speed));
            return Mathf.Clamp(action.x,-cap,cap);
        }

        void Change(Stage next)
        {
            Phase=next;
            ticks=0;
            dwell=stall=0;
            if(next==Stage.Weigh) {weightSum=0;loadTicks=0;EstimatedKg=0;}
            if(Finished) SpeedCommand=SteeringCommand=0;
        }

        public void Stop(string reason)
        {
            Fault=reason;
            Change(Stage.Fault);
        }

        bool Stable(bool valid,float seconds)
        {
            dwell=valid?dwell+Dt:0;
            return dwell>=seconds;
        }

        void MoveAxes(ScoopSample m,float lift,float curl,float vl=.09f,float vt=.14f)
        {
            // Tracking anti-windup: a force-limited cylinder must not accumulate a large target lead.
            LiftCommand=Mathf.MoveTowards(Mathf.Clamp(LiftCommand,m.Lift-.009f,m.Lift+.009f),lift,vl*Dt);
            CurlCommand=Mathf.MoveTowards(Mathf.Clamp(CurlCommand,m.Curl-.015f,m.Curl+.015f),curl,vt*Dt);
        }

        bool At(ScoopSample m,float lift,float curl) =>
            Mathf.Abs(m.Lift-lift)<.001f && Mathf.Abs(m.Curl-curl)<.0015f;

        void Observe(ScoopSample m)
        {
            Elapsed+=Dt;
            ticks++;
            position+=m.Speed*Dt;
            lip=position+m.LipReach;
            ForceN=Mathf.Lerp(ForceN,m.LeftN+m.RightN,.11f);
            float slip=m.WheelSpeed>.1f?Mathf.Clamp01((m.WheelSpeed-m.Speed)/m.WheelSpeed):0;
            Slip=Mathf.Lerp(Slip,slip,.1f);
            // Empty moving force varies by less than 1 kN along the low-lift filling path.
            float unloaded=Mathf.Lerp(TareAtCutN,46780f,Mathf.InverseLerp(CutLift,CarryLift,m.Lift));
            Resistance=Mathf.Clamp01((ForceN-unloaded)/110000f);
            bool hard=Mathf.Max(Mathf.Abs(m.LeftN),Mathf.Abs(m.RightN))>105000 || Mathf.Abs(m.CurlN)>109000;
            overload=hard?overload+Dt:0;
            if(!Finite(position+lip+m.Lift+m.Curl+m.Angle+m.LiftSplit+m.LipHeight+m.HeelHeight+
                       m.LeftN+m.RightN+m.CurlN+m.WheelSpeed+m.Yaw+m.CrossTrack)) Stop("Non-finite measurement");
            else if(overload>.25f || Mathf.Abs(m.LiftSplit)>.005f) Stop("Cylinder overload or lift mismatch");
            else if(Mathf.Abs(m.Angle)>.09f) Stop("Lost straight-line alignment");
            else if(TimeInPhase>17) Stop("Time limit in "+Phase);
            else if(Elapsed>1 && Mathf.Min(m.LipHeight,m.HeelHeight)<.004f) Stop("Ground clearance");
        }
        static bool Finite(float x)=>!float.IsNaN(x)&&!float.IsInfinity(x);

        public void Step(ScoopSample m)
        {
            if(Finished) return;
            Observe(m);
            if(Finished) return;
            float v=0;
            SteeringCommand=Mathf.Clamp(-2*m.Angle,-.08f,.08f);
            switch(Phase) {
            case Stage.Lower:
                MoveAxes(m,CutLift,CutCurl);
                if(Stable(At(m,CutLift,CutCurl)&&Mathf.Abs(m.Speed)<.03f,.55f)) {
                    if(m.LipHeight>.11f || Mathf.Abs(m.HeelHeight-m.LipHeight)>.04f) {
                        Stop("Cutting posture out of tolerance"); return;
                    }
                    origin=position;
                    TareAtCutN=ForceN;
                    Change(Stage.Scan);
                }
                break;
            case Stage.Scan:
                if(!m.ScanReady) break;
                if(!Finite(m.ToeRange) || m.ToeRange<.4f || m.ToeRange>5.8f) {
                    Stop("No traversable sand face in range");return;
                }
                ScanDistance=m.ToeRange;
                toe=lip+m.ToeRange;
                Change(Stage.Approach);
                break;
            case Stage.Approach:
                v=Travel(m,toe-lip,.83f,.7f,.41f);
                if(toe-lip<.78f) Change(Stage.Probe);
                break;
            case Stage.Probe:
                v=.41f;
                if(Stable(ForceN>TareAtCutN+4400 || Slip>.2f,.08f)) {
                    if(Mathf.Abs(lip-toe)>.82f) { Stop("Contact outside scanned face");return; }
                    contactLip=lip;
                    contactRear=position;
                    progressTime=Elapsed;
                    progressAt=position;
                    Change(Stage.Cut);
                } else if(lip>toe+.86f) { Stop("No contact after probe"); return; }
                break;
            case Stage.Cut:
            case Stage.Fill:
                Advance=Mathf.Max(Advance,lip-contactLip);

                if(Elapsed-progressTime>.4f) {
                    stall=position-progressAt<.025f?stall+Elapsed-progressTime:0;
                    progressAt=position;
                    progressTime=Elapsed;
                }
                if(stall>1.25f) {Stop("Stalled in sand");return;}
                var rates=fill.Compute(Advance,Resistance,Slip,stall>0,Phase==Stage.Fill);
                if(!Finite(rates.Feed+rates.Lift+rates.Curl)) {Stop("Invalid fill rates");return;}
                v=Mathf.Clamp(rates.Feed,0,.45f);
                if(Phase==Stage.Cut && rates.StartFilling) Change(Stage.Fill);
                if(Phase==Stage.Cut && Advance>.80f) {Stop("Fill not engaged");return;}
                if(Phase==Stage.Fill) {
                    MoveAxes(m,CarryLift,CarryCurl,Mathf.Clamp(rates.Lift,0,.09f),Mathf.Clamp(rates.Curl,0,.14f));
                    if(Advance>1.52f || position-contactRear>1.46f || m.Curl>.089f) {
                        Change(Stage.Breakout);v=0;
                    }
                }
                break;
            case Stage.Breakout:
                Advance=Mathf.Max(Advance,lip-contactLip);
                MoveAxes(m,CarryLift,CarryCurl,.046f,.075f);
                if(Stable(At(m,CarryLift,CarryCurl) && Mathf.Abs(m.Speed)<.035f,.42f))
                    Change(Stage.Reverse);
                break;
            case Stage.Reverse:
                if(ExitDistance<1.75f) v=Travel(m,ExitDistance-1.75f,.81f,1.9f,.16f);
                if(ExitDistance>=1.75f) {v=0; Change(Stage.Weigh);}
                break;
            case Stage.Weigh:
                if(!At(m,CarryLift,CarryCurl)||Mathf.Abs(m.Speed)>.025f) {
                    dwell=0;loadTicks=0;weightSum=EstimatedKg=0;break;
                }
                dwell+=Dt;
                if(dwell>.48f) {
                    weightSum+=ForceN;
                    loadTicks++;
                    EstimatedKg=Mathf.Max(0,(weightSum/loadTicks-TareN)/NewtonPerKg);
                }
                if(loadTicks>=100) {
                    if(EstimatedKg<MinimumKg) Stop("Insufficient load from lift-force estimate");
                    else Change(Cycle==requested?Stage.Complete:Stage.ReturnLift);
                }
                break;
            // Test fixture only: put the first loads back onto the same physical pile.
            case Stage.ReturnLift:
                MoveAxes(m,ReturnHeight,CarryCurl);
                if(At(m,ReturnHeight,CarryCurl)) Change(Stage.ReturnAdvance);
                break;
            case Stage.ReturnAdvance:
                // Stay on the hard apron rather than driving the front tyres up the disturbed toe.
                float gap=contactRear+.93f-position;
                if(gap>=.03f) v=Travel(m,gap,.62f,1.6f,.15f);
                if(gap<.03f) {v=0; Change(Stage.Tip);}
                break;
            case Stage.Tip:
                if(TimeInPhase<.50f || Mathf.Abs(m.Speed)>.04f) break;
                MoveAxes(m,ReturnHeight,ReturnTilt);
                if(Stable(At(m,ReturnHeight,ReturnTilt),1.45f)) Change(Stage.Recover);
                break;
            case Stage.Recover:
                MoveAxes(m,ReturnHeight,.04f);
                if(At(m,ReturnHeight,.04f)) Change(Stage.BackAway);
                break;
            case Stage.BackAway:
                if(position>origin+.02f) v=Travel(m,origin-position,.9f,1.6f,.15f);
                if(position<contactRear-.85f) MoveAxes(m,.03f,.04f);
                if(position<=origin+.02f) {
                    v=0;
                    if(Mathf.Abs(m.Speed)<.03f) {
                        Cycle++;
                        Advance=EstimatedKg=Resistance=ScanDistance=0;
                        Change(Stage.Lower);
                    }
                }
                break;
            }
            SpeedCommand=Finished?0:Mathf.MoveTowards(SpeedCommand,v,Dt*1.2f);
        }
    }
}
