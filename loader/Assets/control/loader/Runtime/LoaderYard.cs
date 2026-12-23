using System;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEngine;

namespace LoaderWork
{
    [Serializable]
    public struct WorkPose
    {
        public Vector2 Point;
        public float Yaw, Articulation;
        public WorkPose(Vector2 point, float yaw, float articulation = 0)
        {
            Point = point;
            Yaw = yaw;
            Articulation = articulation;
        }
        public static WorkPose Read(LoaderActuation vehicle)
        {
            Transform axle = vehicle.RearAxle;
            return new WorkPose(new Vector2(axle.position.z, -axle.position.x),
                Mathf.Atan2(-axle.forward.x, axle.forward.z), vehicle.Articulation);
        }
        public static Vector2 ToMap(Vector3 world) => new Vector2(world.z, -world.x);
        public Vector2 Heading => new Vector2(Mathf.Cos(Yaw), Mathf.Sin(Yaw));
    }

    public sealed class LoaderYard : MonoBehaviour
    {
        public LoaderActuation Vehicle;
        public DeformableTerrain Terrain;
        public Transform Bin;
        public Vector3 BinInterior = new Vector3(1.6f, .33f, 1.70f);
        public float PileCenterX = -1.55f, PileToe = 2.45f, PileBack = 4.1f, PileHalfWidth = 1.0f;
        public Rect DriveBounds = new Rect(-6.2f, -5.8f, 12f, 11.6f);
        public AGXUnity.Collide.Box[] Obstacles;
        public Transform Wait, PileApproach, ReverseClear, BoxApproach, BoxDock, BoxExit, ReturnClear;
        public float CutLift = .016f, CutTilt = .032f;
        public float TravelLift = -.021f, CarryTilt = -.032f;
        public float HighLift = -.093f, DumpTilt = .069f;
        public float CutDistance = .55f;
        public float BoxCapacityKg = 250;
        public float SingleScoopKg = 12f;
        public float ReservedKg = 32f;
        public int TargetCycles = 10;

        public bool ContainsBin(Vector3 world, float margin = 0)
        {
            Vector3 p = Bin.InverseTransformPoint(world);
            return Mathf.Abs(p.x) <= BinInterior.x * .5f - margin &&
                Mathf.Abs(p.z) <= BinInterior.z * .5f - margin &&
                p.y >= 0 && p.y <= BinInterior.y;
        }

        static readonly float[] Lanes = { 0, -.31f, .31f, -.55f, .55f };

        public float LaneOffset(int round, int retry) => Lanes[(round + retry) % Lanes.Length];

        public bool FindSourceApproach(int round, int retry, out WorkPose pose)
        {
            pose = Station(PileApproach);
            float lane = PileCenterX + LaneOffset(round, retry);
            pose.Point.y = -lane;
            float element = Terrain.ElementSize;
            Vector3 origin = Terrain.transform.position;
            float lastCut = PileBack - .42f;
            for (float z = PileToe + .10f; z < lastCut; z += element)
            {
                int row = Mathf.RoundToInt((z - origin.z) / element);
                int center = Mathf.RoundToInt((lane - .08f - origin.x) / element);
                int across = Mathf.RoundToInt(.18f / element);
                float height = (Terrain.GetHeight(center - across, row) + Terrain.GetHeight(center, row) +
                    Terrain.GetHeight(center + across, row)) / 3;
                if (height < .15f) continue;
                // The active cutting edge leads the rear axle by about 1.46 m.
                // Start just ahead of contact so the vehicle can establish low speed.
                pose.Point.x = Mathf.Max(pose.Point.x, z - 1.66f);
                return true;
            }
            return false;
        }

        public bool ContainsOpening(Vector3 world)
        {
            Vector3 p = Bin.InverseTransformPoint(world);
            return Mathf.Abs(p.x) < BinInterior.x * .5f - .10f &&
                Mathf.Abs(p.z) < BinInterior.z * .5f - .08f && p.y > BinInterior.y + .04f;
        }

        public bool OverBinStructure(Vector3 world, float margin)
        {
            Vector3 p = Bin.InverseTransformPoint(world);
            return Mathf.Abs(p.x) < BinInterior.x * .5f + .065f + margin &&
                Mathf.Abs(p.z) < BinInterior.z * .5f + .065f + margin;
        }

        public WorkPose Station(Transform station)
        {
            return new WorkPose(WorkPose.ToMap(station.position), Mathf.Atan2(-station.forward.x, station.forward.z));
        }
    }
}
