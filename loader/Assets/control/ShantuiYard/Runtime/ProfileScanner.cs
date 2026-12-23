using UnityEngine;
using System.Collections.Generic;

namespace ShantuiYard
{
    public interface ISandSensor
    {
        ScoopSample Read(bool scanFace);
    }

    // Five vertical fans against the synchronized Unity TerrainCollider.
    // This reduced range sensor is for a clear straight lane, not obstacle detection.
    public sealed class ProfileScanner:ISandSensor
    {
        readonly LoaderLpv.ShantuiElectricDrive drive;
        readonly AGXUnity.Model.DeformableTerrainShovel shovel;
        readonly TerrainCollider target;
        readonly Vector3 heel;
        float crossTrack;
        public ProfileScanner(LoaderLpv.ShantuiElectricDrive machine,AGXUnity.Model.DeformableTerrainShovel bucket,
                              TerrainCollider surface, Vector3 bottom)
        {
            drive=machine; shovel=bucket; target=surface; heel=bottom;
        }
        public ScoopSample Read(bool scanFace)
        {
            var lip=shovel.CuttingEdge.Center;
            var rear=drive.Rear;
            float wheel=0;
            foreach(var w in drive.Wheels) wheel-=w.GetCurrentSpeed()*drive.Radius/drive.Wheels.Length;
            // Ideal speed/heading transducers in this lane. No global position feedback.
            float yaw=Mathf.Atan2(-rear.forward.x,rear.forward.z);
            crossTrack+=drive.Speed*Mathf.Sin(yaw)*ScoopController.Dt;
            return new ScoopSample {
                Speed=drive.Speed, WheelSpeed=wheel, Angle=drive.Gamma, Lift=drive.Lift,
                CrossTrack=crossTrack, Yaw=yaw,
                Curl=drive.Bucket.Position, LiftSplit=drive.LeftLift.Position-drive.RightLift.Position,
                LeftN=drive.LeftLift.Force,RightN=drive.RightLift.Force,CurlN=drive.Bucket.Force,
                LipHeight=lip.y,HeelHeight=shovel.transform.TransformPoint(heel).y,
                LipReach=Vector3.Dot(lip-rear.position,Vector3.ProjectOnPlane(rear.forward,Vector3.up).normalized),
                ScanReady=scanFace,ToeRange=scanFace?Scan(target,drive.Front,lip):0
            };
        }

        static float Scan(TerrainCollider surface, Transform front, Vector3 edge)
        {
            var ranges=new List<float>(Ranges(surface,front,edge));
            ranges.RemoveAll(x => x<0);
            if(ranges.Count<3) return float.NaN;
            ranges.Sort();
            return ranges[ranges.Count/2];
        }

        public static float[] Ranges(TerrainCollider surface, Transform front, Vector3 edge)
        {
            var ranges=new[]{-1f,-1f,-1f,-1f,-1f};
            var f=Vector3.ProjectOnPlane(front.forward,Vector3.up).normalized;
            var lateral=Vector3.Cross(Vector3.up,f);
            var mount=front.position+Vector3.up*1.96f+f*.55f;
            for(int i=-2;i<=2;i++) {
                var start=mount+lateral*(i*.39f);
                int consecutive=0;
                float candidate=0;
                for(int deg=108;deg>=24;deg--) {
                    float pitch=deg*.5f*Mathf.Deg2Rad;
                    var dir=f*Mathf.Cos(pitch)-Vector3.up*Mathf.Sin(pitch);
                    if (!surface.Raycast(new Ray(start,dir),out var hit,12f)) {consecutive=0;continue;}
                    var diff=hit.point-edge;
                    float distance=Vector3.Dot(diff,f);
                    if(distance<.12f || diff.y<.075f) {consecutive=0;continue;}
                    if(consecutive++==0) candidate=distance-.18f;
                    if(consecutive>=3) {ranges[i+2]=candidate;break;}
                }
            }
            return ranges;
        }
    }
}
