using System.Collections.Generic;
using AGXUnity.Utils;
using UnityEngine;

namespace LoaderWork
{
    public struct MaterialReading
    {
        public double Bucket, Bin, Source, Outside, MovingIntoBin, Solid;
        public float BinTop;
        public int Grains;
    }

    public sealed class LoaderMaterialLedger
    {
        readonly LoaderYard yard;
        readonly HashSet<uint> visited = new HashSet<uint>();
        public LoaderMaterialLedger(LoaderYard yard) => this.yard = yard;

        public MaterialReading Read()
        {
            var result = new MaterialReading
            {
                Solid = yard.Terrain.Native.calculateTotalSolidMass(),
                Bucket = yard.Vehicle.Shovel.Native.getInnerSoilMass()
            };
            result.Source = result.Solid;
            visited.Clear();
            var particles = yard.Terrain.GetParticles();
            var shovel = yard.Vehicle.Shovel;
            Vector3 lip = shovel.CuttingEdge.Center;
            Vector3 top = shovel.TopEdge.Center;
            var forward = yard.Vehicle.FrontAxle.forward;
            Vector3 middle = (top + lip) * .5f;
            for (uint i = 0; i < particles.size(); i++)
            {
                var grain = particles.at(i);
                if (!visited.Add(grain.getId())) continue;
                Vector3 world = grain.getPosition().ToHandedVector3();
                double mass = grain.getMass();
                result.Grains++;
                if (yard.ContainsBin(world))
                {
                    float height = yard.Bin.InverseTransformPoint(world).y + (float)grain.getRadius();
                    result.BinTop = Mathf.Max(result.BinTop, height);
                    if (grain.getVelocity().ToHandedVector3().sqrMagnitude < .0121f)
                        result.Bin += mass;
                    else
                        result.MovingIntoBin += mass;
                }
                else
                {
                    Vector3 offset = world - middle;
                    bool nearShovel = Mathf.Abs(Vector3.Dot(offset, yard.Vehicle.FrontAxle.right)) < .37f &&
                        Mathf.Abs(Vector3.Dot(offset, forward)) < .36f && Mathf.Abs(offset.y) < .35f;
                    // The native inner-volume reading accounts for particles held in the bucket.
                    // Below the source boundary, count the detached stock separately.
                    if (!nearShovel && world.z >= yard.PileToe - .25f && world.z <= yard.PileBack + .25f &&
                        Mathf.Abs(world.x - yard.PileCenterX) <= yard.PileHalfWidth + .25f)
                        result.Source += mass;
                    else
                        result.Outside += mass;
                }
            }
            return result;
        }
    }
}
