using System;
using System.IO;
using AGXUnity.Utils;
using UnityEngine;
using UnityEngine.Rendering;

namespace ShantuiYard
{
    // Simulation side only. The local sensor messages never carry map position or a target name.
    public sealed class IndoorRig : MonoBehaviour
    {
        public Transform Mast;
        public Camera Front, Overhead;
        public Shader RangeShader;
        public Transform TestCrate;
        public bool BlockRoute;
        public bool WrongTag;
        public enum Positioning { Original, WallsWithTargets, Amcl, FastLioNdt }
        [Tooltip("Select a ROS 2 localization backend before entering Play. YARD_LOCALIZER overrides this setting.")]
        public Positioning Localizer;
        public string Backend { get; private set; }
        [Tooltip("Moving load crossing the transfer aisle. Disable for the clear-aisle baseline.")]
        public bool CrossTraffic=true;
        [Tooltip("Delayed start, then a second crossing in the opposite direction.")]
        public bool ReturnTraffic=true;
        public Renderer Destination;
        public Material WrongMaterial;
        System.Random noise,profileNoise;
        public int SensorSeed {get;private set;}
        readonly float[] ring = new float[720];
        readonly float[] returns = new float[3*(360*15+241*105)];
        readonly float[] slopes = {8,12,16,19,22,25,28,31,35,39,43,48,53,59,65};
        readonly byte[] bytes = new byte[3*(360*15+241*105)*4];
        const int Lidars=(1<<22)|(1<<23)|(1<<0);
        LioRig lioRig;
        Texture2D color, depth;
        RenderTexture view, distance;
        AGXUnity.RigidBody body;
        AGXUnity.RigidBody pallet, probe;
        AGXUnity.Collide.Box palletBox;
        AGXUnity.Simulation sim;
        YardDriver driver;
        AisleTraffic aisle;
        // Ground truth for the trial log only. No traffic data is added to Packet.
        public bool TrafficReady => pallet && pallet.Native!=null && pallet.Native.getEnable() &&
            pallet.Native.getMotionControl()==agx.RigidBody.MotionControl.KINEMATICS &&
            palletBox && palletBox.NativeGeometry!=null && palletBox.NativeGeometry.getEnable() &&
            palletBox.NativeGeometry.getEnableCollisions() && !palletBox.NativeGeometry.isSensor();
        public Vector3 TrafficPosition => pallet && pallet.Native!=null ?
            pallet.Native.getPosition().ToHandedVector3() : Vector3.zero;
        public int TrafficHits {get;private set;}
        public int ProbeContacts {get;private set;}
        public float ProbePeakN {get;private set;}
        public float ProbeVelocity => probe ? probe.LinearVelocity.x : 0;
        int scans, lifts;
        string previous;
        int observedCycle;
        Camera rockView;
        bool save;
        public Texture Preview => view;
        public Transform Hall;
        public void Begin(YardDriver job)
        {
            SensorSeed=int.Parse(Environment.GetEnvironmentVariable("YARD_SENSOR_SEED")??"1173",
                                 System.Globalization.CultureInfo.InvariantCulture);
            noise=new System.Random(SensorSeed);
            // Extra profile rays must not advance the odometry noise stream.
            profileNoise=new System.Random(SensorSeed^0x51ab);
            Debug.Log($"Yard lidar noise seed={SensorSeed}");
            if(SystemInfo.graphicsDeviceType==GraphicsDeviceType.Null)
                throw new InvalidOperationException("Indoor rig needs a GPU. Remove -nographics.");
            if(!RangeShader || !RangeShader.isSupported) throw new InvalidOperationException("Missing depth pass");
            body=job.Drive.Rear.GetComponentInParent<AGXUnity.RigidBody>();
            save=Environment.GetEnvironmentVariable("YARD_CAPTURE")=="1";
            BlockRoute |= Environment.GetEnvironmentVariable("YARD_CRATE")=="1";
            WrongTag |= Environment.GetEnvironmentVariable("YARD_WRONG")=="1";
            var traffic=Environment.GetEnvironmentVariable("YARD_TRAFFIC");
            if(traffic!=null && traffic!="0" && traffic!="1" && traffic!="return" && !(job.Dual && traffic=="mixed"))
                throw new InvalidOperationException("Unknown YARD_TRAFFIC mode");
            if(traffic!=null) ReturnTraffic=traffic=="return";
            CrossTraffic=!WrongTag && !BlockRoute && (traffic==null ? CrossTraffic : traffic!="0");
            if(job.Dual && CrossTraffic && (traffic==null || traffic=="mixed"))
                aisle=new AisleTraffic(job.Rock);
            TestCrate.gameObject.SetActive(BlockRoute || CrossTraffic);
            if(CrossTraffic || BlockRoute) BeginTraffic(job);
            if(WrongTag)
                Destination.sharedMaterial=WrongMaterial;
            color=new Texture2D(480,320,TextureFormat.RGB24,false);
            depth=new Texture2D(62,82,TextureFormat.RFloat,false,true);
            Front.targetTexture=view=new RenderTexture(480,320,24);
            Overhead.targetTexture=distance=new RenderTexture(62,82,24,RenderTextureFormat.RFloat,RenderTextureReadWrite.Linear);
            if(job.Dual) {
                rockView=job.Dual.RockOverhead;
                rockView.targetTexture=distance;
                if(WrongTag) job.Dual.RockDestination.sharedMaterial=WrongMaterial;
            }
            // Explicit 'walls' gives the old estimator the same modified scene
            // as the other two backends. Unset preserves historical trials.
            Backend=Environment.GetEnvironmentVariable("YARD_LOCALIZER");
            if(string.IsNullOrEmpty(Backend))
                Backend=new[]{"","walls","amcl","lio_ndt"}[(int)Localizer];
            if(Backend!="" && Backend!="walls" && Backend!="amcl" && Backend!="lio_ndt")
                throw new InvalidOperationException("Invalid YARD_LOCALIZER");
            if(Backend!="") {
                var targets=LioRig.InstallTargets(Hall);
                if(Backend!="walls") lioRig=new LioRig(SensorSeed,Lidars,targets);
            }
            Debug.Log("Yard localization: "+(Backend=="" ? "original" : Backend));
            Physics.SyncTransforms();
        }

        void BeginTraffic(YardDriver job)
        {
            driver=job;
            sim=AGXUnity.Simulation.Instance;
            if(CrossTraffic) TestCrate.localScale=new Vector3(1.1f,1.6f,1.1f);
            TestCrate.position=TrafficTarget(0);
            // The native rigid body moves the very same transform as the renderer
            // and Unity raycast collider. AGX uses explicit world half extents.
            var sensorBox=TestCrate.GetComponent<BoxCollider>();
            if(!sensorBox || !sensorBox.enabled || sensorBox.isTrigger || sensorBox.center!=Vector3.zero)
                throw new InvalidOperationException("Missing centered pallet lidar collider");
            pallet=TestCrate.gameObject.AddComponent<AGXUnity.RigidBody>();
            pallet.MotionControl=agx.RigidBody.MotionControl.KINEMATICS;
            palletBox=TestCrate.gameObject.AddComponent<AGXUnity.Collide.Box>();
            palletBox.HalfExtents=.5f*Vector3.Scale(sensorBox.size,TestCrate.lossyScale);
            pallet.GetInitialized<AGXUnity.RigidBody>();
            if(!TrafficReady || palletBox.NativeGeometry.getRigidBody()==null)
                throw new InvalidOperationException("AGX pallet collision not active");
            sim.ContactCallbacks.OnContactAndForce(PalletContact,palletBox);
            sim.StepCallbacks.PostStepForward+=AfterTraffic;

            // Independent batch test. A free AGX sphere hits the right face.
            if(Application.isBatchMode && Environment.GetEnvironmentVariable("YARD_PROBE")=="1") {
                var ball=new GameObject("AGX | Pallet impact probe");
                ball.transform.position=TestCrate.position+Vector3.right*(palletBox.HalfExtents.x+.30f);
                probe=ball.AddComponent<AGXUnity.RigidBody>();
                ball.AddComponent<AGXUnity.Collide.Sphere>().Radius=.1f;
                probe.GetInitialized<AGXUnity.RigidBody>();
                probe.LinearVelocity=Vector3.left*2;
            }
        }

        bool PalletContact(ref AGXUnity.ContactData c)
        {
            if(!c.Enabled || !c.Component1 || !c.Component2) return false;
            var other=c.Component1.transform==TestCrate ? c.Component2.transform : c.Component1.transform;
            if(!c.HasContactPointForceData && other.IsChildOf(driver.Drive.transform))
                TrafficHits++;
            if(probe && other==probe.transform && c.HasContactPointForceData) {
                ProbeContacts++;
                ProbePeakN=Mathf.Max(ProbePeakN,c.TotalNormalForce.magnitude);
            }
            return false;  // Never suppress or alter the physical response.
        }

        Vector3 TrafficTarget(int tick)
        {
            if(BlockRoute) return new Vector3(Mathf.Clamp(6.3f-.025f*tick,0,4.5f),.7f,.75f);
            if(aisle!=null) return aisle.Target(tick,driver.Rock,driver.Stage);
            float x=9.5f-.0046f*tick;
            if(ReturnTraffic)
                x=tick<8280 ? 1.8f-.0046f*Mathf.Max(0,tick-1766) : -16.5f+.0046f*(tick-8280);
            return new Vector3(Mathf.Clamp(x,-16.5f,9.5f),.8f,-15.27f);
        }

        // At pre-step t the lidar sees the integrated pose at t. Only command
        // the velocity for [t, t+dt], including the last step before a reversal.
        public void MovePallet(int tick)
        {
            if(!TrafficReady) throw new InvalidOperationException("AGX pallet collision lost");
            pallet.LinearVelocity=(TrafficTarget(tick+1)-TrafficPosition)/sim.TimeStep;
            Physics.SyncTransforms();
        }

        void AfterTraffic()
        {
            if(driver.Done) pallet.LinearVelocity=Vector3.zero;
        }

        public string AuditTraffic()
        {
            var pos=TestCrate.position;
            var native=TrafficPosition;
            return FormattableString.Invariant($",{pos.x:F4},{pos.z:F4},{(CrossTraffic ? 1 : 0)},{(TrafficReady ? 1 : 0)},{native.x:F5},{native.z:F5},{TrafficHits},{ProbeContacts},{ProbePeakN:F3},{ProbeVelocity:F5},{SensorSeed}");
        }

        float Jitter() => Jitter(noise);
        static float Jitter(System.Random rng) => (float)((rng.NextDouble()+rng.NextDouble()+rng.NextDouble()-1.5)*.008);
        string Packed(float[] data,int n)
        {
            Buffer.BlockCopy(data,0,bytes,0,n*4);
            return Convert.ToBase64String(bytes,0,n*4);
        }

        int Fan(Vector3 origin,Vector3 f,Vector3 left,int n,float pitch,int count,float start,float step,System.Random rng=null)
        {
            float angle=pitch*Mathf.Deg2Rad;
            float c=Mathf.Cos(angle), down=-Mathf.Sin(angle);
            for(int i=0;i<count;i++) {
                float az=(start+i*step)*Mathf.Deg2Rad;
                float x=c*Mathf.Cos(az), y=c*Mathf.Sin(az);
                if(!Physics.Raycast(origin,x*f+y*left+down*Vector3.up,out var hit,34,Lidars,QueryTriggerInteraction.Ignore)) continue;
                float r=hit.distance+Jitter(rng??noise);
                returns[n++]=r*x;
                returns[n++]=r*y;
                returns[n++]=4.25f+r*down;
            }
            return n;
        }

        void Lidar(Vector3 f,Packet p,bool dense,bool dual,bool monitor)
        {
            Vector3 left=Vector3.Cross(f,Vector3.up), origin=Mast.position;
            for(int i=0;i<ring.Length;i++) {
                float a=i*(Mathf.PI/360);
                Vector3 dir=f*Mathf.Cos(a)+left*Mathf.Sin(a);
                ring[i]=Physics.Raycast(origin,dir,out var hit,90,Lidars,QueryTriggerInteraction.Ignore)
                    ? hit.distance+Jitter() : 0;
            }
            p.laser=Packed(ring,ring.Length);
            int n=0;
            foreach(float pitch in slopes) n=Fan(origin,f,left,n,pitch,360,0,1);
            if(dense||monitor) {
                int half=dual ? 60 : 40;
                for(int j=0;j<105;j++) n=Fan(origin,f,left,n,12+j*.35f,4*half+1,-half,.5f,monitor?profileNoise:noise);
            }
            p.cloud=Packed(returns,n);
        }

        void Capture(Camera camera, Texture2D pixels, bool range)
        {
            var old=RenderTexture.active;
            try {
                if(range) camera.RenderWithShader(RangeShader,"");
                else camera.Render();
                RenderTexture.active=camera.targetTexture;
                pixels.ReadPixels(new Rect(0,0,pixels.width,pixels.height),0,0,false);
                pixels.Apply(false,false);
            } finally { RenderTexture.active=old; }
        }

        [Serializable] class Packet {
            public int tick;
            public float wheel_speed,gyro,gamma,lift,curl,split,left_n,right_n,curl_n,
                         lip_height,heel_height,reach,hopper_kg;
            public string laser,cloud,rgb,depth,scale_id;
            public float[] imu6;
            public string lio;
            public bool stop,enabled=true,valid;
        }

        [Serializable] sealed class DualPacket : Packet {
            public float h03_kg,h04_kg;
            public bool scales_ready;
        }

        public string Observe(YardDriver job,ScoopSample m,string stage)
        {
            int tick=job.Tick;
            if(BlockRoute || CrossTraffic) MovePallet(tick);
            var rear=job.Drive.Rear;
            var f=Vector3.ProjectOnPlane(rear.forward,Vector3.up).normalized;
            bool source=stage=="Scan", target=stage=="Raise" && previous!="Raise";
            bool survey=job.Dual && stage=="Seal" && previous!="Seal";
            bool detail=source||target;
            bool uncovered=stage=="LowerClear" && previous!="LowerClear";
            bool check=stage=="Verify" && previous!="Verify";
            previous=stage;
            // Virtual roll/pitch compensation. Only the sensor origin and rays use world transforms.
            Mast.SetPositionAndRotation(rear.position+Vector3.up*3.66f,Quaternion.LookRotation(f,Vector3.up));
            var drive=job.Drive;
            // Both load cells are sampled before Observe. Particle counts remain audit-only.
            Packet p=job.Dual ? new DualPacket {
                h03_kg=job.Hopper.Kg,h04_kg=job.Dual.RockHopper.Kg,
                scales_ready=job.Hopper.Ready && job.Dual.RockHopper.Ready
            } : new Packet();
            if(lioRig!=null) {
                p.lio=lioRig.Sample(tick,Mast.position,f);
                p.imu6=lioRig.Imu;
            }
            // AGX converts its angular velocity as a vector. Its y component is
            // positive for +X towards +Z, the map's positive yaw convention.
            p.tick=tick; p.gyro=body.AngularVelocity.y+Jitter()*.1f;
            p.wheel_speed=-(drive.Wheels[2].GetCurrentSpeed()+drive.Wheels[3].GetCurrentSpeed())*drive.Radius*.5f;
            p.gamma=m.Angle; p.lift=m.Lift; p.curl=m.Curl; p.split=m.LiftSplit;
            p.left_n=m.LeftN; p.right_n=m.RightN; p.curl_n=m.CurlN;
            p.lip_height=m.LipHeight; p.heel_height=m.HeelHeight; p.reach=m.LipReach;
            p.scale_id=job.ReceiverId; p.hopper_kg=job.Receiver.Kg;
            p.valid=tick<80||job.Receiver.Ready; p.stop=job.EmergencyStop;
            bool monitor=job.Dual && (stage=="Lower"||stage=="Approach") && tick%20==0;
            if(tick%10==0||detail||survey) Lidar(f,p,detail||survey,job.Dual,monitor);
            if(tick%40==0||detail) {
                Capture(Front,color,false);
                byte[] frame=color.EncodeToJPG(92);
                p.rgb=Convert.ToBase64String(frame);
                if(save && (detail || tick==0))
                    File.WriteAllBytes(job.Output+"_"+(source?"sand"+(++scans):target?"hopper"+(++lifts):"start")+".jpg",frame);
            }
            if(tick%25==0||detail||uncovered||check||(job.Dual && observedCycle!=job.Cycle)) {
                observedCycle=job.Cycle;
                Capture(job.Rock ? rockView : Overhead,depth,true);
                p.depth=Convert.ToBase64String(depth.GetRawTextureData());
            }
            var json=JsonUtility.ToJson(p);
            if(save && (detail||check||uncovered||survey||(lioRig!=null && tick==0)))
                File.WriteAllText(job.Output+"_frame_"+tick+".json",json);
            return json;
        }

        void OnDestroy()
        {
            if(sim) {
                sim.StepCallbacks.PostStepForward-=AfterTraffic;
                sim.ContactCallbacks.Remove(PalletContact);
            }
            if(Front) Front.targetTexture=null;
            if(Overhead) Overhead.targetTexture=null;
            if(rockView) rockView.targetTexture=null;
            if(view) Destroy(view);
            if(distance) Destroy(distance);
            if(color) Destroy(color);
            if(depth) Destroy(depth);
        }
    }
}
