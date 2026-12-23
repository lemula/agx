using System;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEngine;

namespace ShantuiYard
{
    // Origin is the centre of the outside face of the feed wall at grade.
    public sealed class HopperScale : MonoBehaviour
    {
        public const float Rim = 1.45f, Floor = .24f, Width = 4.2f, Depth = 3.2f, Wall = .10f;
        public Constraint Support;
        public float Kg { get; private set; }
        public float RawKg { get; private set; }
        public float InsideKg { get; private set; }
        public float FreeHeight { get; private set; } = Rim - Floor;
        public bool Ready => tareCount >= 50;
        double tare;
        int tareCount;
        float gravity;
        agx.Vec3 force, torque;

        // 100 Hz. The empty scale settles for 0.2 s, then tares once before departure.
        // Do not re-zero between deliveries or substitute the particle count for force.
        public void Sample(DeformableTerrain terrain, int tick)
        {
            if (tick == 0) {
                Support.GetInitialized<Constraint>().Native.setEnableComputeForces(true);
                gravity = -Simulation.Instance.Gravity.y;
                if (!(gravity > .01f)) throw new InvalidOperationException("H03 requires downward gravity");
            }
            if (tick < 20) return;
            if (!Support.Native.getLastForce(0UL, ref force, ref torque))
                throw new InvalidOperationException("H03 support force unavailable");
            double supported = System.Math.Abs(force.y) / gravity;
            if (!(supported > 1 && supported < 1e6))
                throw new InvalidOperationException("Invalid H03 support force");
            if (!Ready) tare += (supported - tare) / ++tareCount;
            RawKg = (float)(supported - tare);
            Kg += .065f * (RawKg - Kg);
            if (tick % 10 == 0) Scan(terrain);
        }

        // Ideal, aperture-limited level scan at 10 Hz. The independent mass audit
        // counts grain centres in the cavity and never feeds the load cell.
        void Scan(DeformableTerrain terrain)
        {
            var grains = terrain.GetParticles();
            var origin = transform.position;
            double sum = 0;
            float top = Floor;
            uint count = (uint)grains.size();
            for (uint i = 0; i < count; i++) {
                var grain = grains.at(i);
                var p = grain.getPosition().ToHandedVector3() - origin;
                if (p.x < Wall || p.x > Wall + Depth || Mathf.Abs(p.z) > Width * .5f ||
                    p.y < Floor || p.y > Rim) continue;
                // Reject falling grains in the level estimate, but include them in the cavity audit.
                if (grain.getVelocity().ToHandedVector3().sqrMagnitude < .04f)
                    top = Mathf.Max(top, p.y + (float)grain.getRadius());
                sum += grain.getMass();
            }
            FreeHeight = Mathf.Max(0, Rim - top);
            InsideKg = (float)sum;
        }
    }
}
