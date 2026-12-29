using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace ShantuiYard
{
    // Co-located IMU and spinning lidar on the existing level-stabilized mast.
    // Unity position and attitude only enter ray creation and inertial sensing.
    internal sealed class LioRig
    {
        const int Columns=360, Steps=10, ColumnsPerStep=Columns/Steps;
        const float Dt=.01f;
        static readonly float[] Elevation={-29,-19,-13,-9,-5,-2,0,1.5f,3,5,9,15};
        readonly Vector3[] rays=new Vector3[Columns*Elevation.Length];
        readonly float[] points=new float[Columns*Elevation.Length*6];
        readonly byte[] packed=new byte[Columns*Elevation.Length*6*sizeof(float)];
        readonly System.Random imuNoise,rangeNoise;
        readonly int mask;
        readonly HashSet<int> reflectors;
        Vector3 previousOrigin,previousForward,previousVelocity;
        int count,lastTick=-1;
        public float[] Imu { get; } = new float[6];

        public LioRig(int seed,int layers,HashSet<int> targets)
        {
            mask=layers;
            reflectors=targets;
            imuNoise=new System.Random(seed^0x37fa);
            rangeNoise=new System.Random(seed^0x590d);
            for(int i=0;i<Columns;i++) {
                float angle=i*2*Mathf.PI/Columns;
                for(int ring=0;ring<Elevation.Length;ring++) {
                    float pitch=Elevation[ring]*Mathf.Deg2Rad;
                    float horizontal=Mathf.Cos(pitch);
                    rays[i*Elevation.Length+ring]=new Vector3(horizontal*Mathf.Cos(angle),
                        horizontal*Mathf.Sin(angle),Mathf.Sin(pitch));
                }
            }
        }

        // Six wall-mounted, high reflectance targets share one finish. The
        // laser measures intensity, never a landmark ID or its coordinates.
        public static HashSet<int> InstallTargets(Transform hall)
        {
            const string map="control/ShantuiYard/ROS2/src/shantui_localization/config/hall.csv";
            var lines=File.ReadAllLines(Path.Combine(Application.dataPath,map));
            if(lines.Length<5 || lines[0]!="xmin,xmax,ymin,ymax,zmin,zmax")
                throw new InvalidDataException("Invalid lidar survey");
            var material=hall.Find("Structure Finish Amber").GetComponent<Renderer>().sharedMaterial;
            var ids=new HashSet<int>();
            for(int i=1;i<lines.Length;i++) {
                float[] b=Array.ConvertAll(lines[i].Split(','),s=>float.Parse(s,CultureInfo.InvariantCulture));
                if(b.Length!=6 || !(b[1]>b[0] && b[3]>b[2] && b[5]>b[4]))
                    throw new InvalidDataException("Invalid lidar target bounds");
                var min=new Vector3(b[0],b[4],b[2]);
                var max=new Vector3(b[1],b[5],b[3]);
                var target=GameObject.CreatePrimitive(PrimitiveType.Cube);
                target.name="Survey reflector";
                target.layer=22; // Hall laser geometry, outside the working envelope.
                target.transform.SetParent(hall,false);
                target.transform.localPosition=(min+max)*.5f;
                target.transform.localScale=max-min;
                target.GetComponent<Renderer>().sharedMaterial=material;
                ids.Add(target.GetComponent<Collider>().GetInstanceID());
            }

            // The visible roof is batched on a camera cutaway layer with no
            // collider. Add the underside at the actual ceiling height.
            var ceiling=new GameObject("Lidar ceiling");
            ceiling.layer=22;
            ceiling.transform.SetParent(hall,false);
            ceiling.transform.localPosition=new Vector3(18,10.62f,-8);
            ceiling.AddComponent<BoxCollider>().size=new Vector3(78,.24f,48);
            return ids;
        }

        static float Noise(System.Random rng) => (float)(rng.NextDouble()+rng.NextDouble()+rng.NextDouble()-1.5);

        void SampleImu(Vector3 origin,Vector3 forward)
        {
            // The finite difference follows the antenna's arc about the
            // articulation point, including acceleration under braking.
            Vector3 velocity=(origin-previousOrigin)/Dt;
            Vector3 acceleration=(velocity-previousVelocity)/Dt+9.81f*Vector3.up;
            previousVelocity=velocity;
            Vector3 left=Vector3.Cross(forward,Vector3.up);
            float yawRate=Mathf.Atan2(-Vector3.Dot(previousForward,left),
                                      Vector3.Dot(previousForward,forward))/Dt;
            Imu[0]=Vector3.Dot(acceleration,forward)+.012f*Noise(imuNoise);
            Imu[1]=Vector3.Dot(acceleration,left)+.012f*Noise(imuNoise);
            Imu[2]=acceleration.y+.012f*Noise(imuNoise);
            // With ideal roll/pitch stabilization only their sensor noise remains.
            Imu[3]=.0004f*Noise(imuNoise);
            Imu[4]=.0004f*Noise(imuNoise);
            Imu[5]=yawRate+.0004f*Noise(imuNoise);
        }

        // At tick zero the car is stationary. Thereafter one revolution is
        // assembled over ten 100 Hz physics steps. Each column is acquired at
        // its own interpolated pose, not projected from the end-of-scan pose.
        public string Sample(int tick,Vector3 origin,Vector3 forward)
        {
            if(tick!=lastTick+1) throw new InvalidOperationException("Lidar sample sequence gap");
            lastTick=tick;
            if(tick==0) { previousOrigin=origin; previousForward=forward; }
            SampleImu(origin,forward);
            int step=tick==0 ? 0 : (tick-1)%Steps;
            int first=step*ColumnsPerStep;
            int end=tick==0 ? Columns : first+ColumnsPerStep;
            if(first==0) count=0;
            for(int i=first;i<end;i++) {
                float phase=(float)i/(Columns-1);
                float u=tick==0 ? 0 : phase*Steps-step;
                Vector3 at=Vector3.Lerp(previousOrigin,origin,u);
                Vector3 f=Vector3.Lerp(previousForward,forward,u).normalized;
                Vector3 left=Vector3.Cross(f,Vector3.up);
                for(int ring=0;ring<Elevation.Length;ring++) {
                    Vector3 ray=rays[i*Elevation.Length+ring];
                    Vector3 dir=ray.x*f+ray.y*left+ray.z*Vector3.up;
                    if(!Physics.Raycast(at,dir,out var hit,90,mask,QueryTriggerInteraction.Ignore)
                       || hit.distance<.25f) continue;
                    float range=hit.distance+.008f*Noise(rangeNoise);
                    points[count++]=ray.x*range;
                    points[count++]=ray.y*range;
                    points[count++]=ray.z*range;
                    points[count++]=phase*.1f; // seconds from scan start
                    points[count++]=ring;
                    points[count++]=(reflectors.Contains(hit.colliderInstanceID) ? 180f : 20f)+4*Noise(rangeNoise);
                }
            }
            previousOrigin=origin;
            previousForward=forward;
            if(tick%Steps!=0) return null;
            int bytes=count*sizeof(float);
            Buffer.BlockCopy(points,0,packed,0,bytes);
            return Convert.ToBase64String(packed,0,bytes);
        }
    }
}
