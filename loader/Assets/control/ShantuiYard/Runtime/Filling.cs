using UnityEngine;

namespace ShantuiYard
{
    // One sample in, three SI velocities out. The sequencer owns all limits and actuators.
    public interface IFillLaw
    {
        FillRates Compute(float advance, float resistance, float slip, bool stalled, bool filling);
    }

    public struct FillRates
    {
        public bool StartFilling;
        public float Feed, Lift, Curl;
    }

    public sealed class Admittance : IFillLaw
    {
        public FillRates Compute(float advance,float resistance,float slip,bool stalled,bool filling)
        {
            bool engage=filling || (advance>.40f && resistance>.14f) ||
                        advance>.57f || resistance>.55f || slip>.25f || stalled;
            float gate=Mathf.InverseLerp(.28f,.53f,advance);
            float lift=Mathf.Lerp(.015f,.042f,Mathf.Clamp01(1.35f*(resistance-.12f)));
            float curl=Mathf.Lerp(.022f,.066f,Mathf.Clamp01(1.4f*(resistance-.16f)));
            if(slip>.25f || stalled) { lift=.052f;gate=1; }
            return new FillRates {
                StartFilling=engage,
                Feed=.42f*Mathf.Clamp01(1-.42f*Mathf.Max(0,resistance-.67f)-1.65f*Mathf.Max(0,slip-.09f)),
                Lift=lift, Curl=curl*gate
            };
        }
    }

    // A/B baseline: same protection and geometry, fixed rates after a fixed penetration.
    public sealed class FixedFeed : IFillLaw
    {
        public FillRates Compute(float advance,float resistance,float slip,bool stalled,bool filling)
            => new FillRates {StartFilling=filling||advance>=.52f,Feed=.4f,Lift=.039f,Curl=.065f};
    }
}
