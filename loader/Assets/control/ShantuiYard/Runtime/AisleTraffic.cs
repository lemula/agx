using UnityEngine;

namespace ShantuiYard
{
    // Scenario stimulus only. Stage events release a timed crossing once per bay,
    // regardless of spawn or travel time. No target or timetable goes to ROS.
    internal sealed class AisleTraffic
    {
        const float Apron=-27.8f, Speed=.46f;
        readonly bool firstRock;
        int pass, approach=-1, release=-1;

        public AisleTraffic(bool startRock) { firstRock=startRock; }

        public Vector3 Target(int tick, bool rock, string stage)
        {
            bool east=pass==0 ? firstRock : !firstRock;
            float start=east ? -18.5f : 1.8f, end=east ? 6.5f : -6.5f;
            float across=east ? -20f : -15.27f;
            // Stay on the apron outside the empty travel area until loading.
            if(pass<2 && approach<0 && rock==east && stage=="Lower") approach=tick;
            if(approach<0) return new Vector3(start,.8f,Apron);
            float z=Mathf.MoveTowards(Apron,across,(tick-approach)*.01f);
            if(release<0 && z==across && stage=="ExitBay")
                release=tick+(east ? 50 : 26);
            if(release<0 || tick<release) return new Vector3(start,.8f,z);

            float elapsed=(tick-release)*.01f;
            float remaining=elapsed-Mathf.Abs(end-start)/Speed;
            if(remaining<=0) return new Vector3(Mathf.MoveTowards(start,end,elapsed*Speed),.8f,across);
            // Clear the turn instead of parking in the other bay's reversing lane.
            z=Mathf.MoveTowards(across,Apron,remaining);
            if(pass==1 || z!=Apron) return new Vector3(end,.8f,z);
            float next=east ? 1.8f : -18.5f;
            float x=Mathf.MoveTowards(end,next,Mathf.Max(0,remaining-(across-Apron)));
            if(x==next) { pass++; approach=release=-1; }
            return new Vector3(x,.8f,z);
        }
    }
}
