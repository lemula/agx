using System;
using UnityEngine;

namespace ShantuiYard
{
    // Display only. All feasibility and path computation runs in shantui_planning.
    [Serializable]
    internal sealed class DispatchMap
    {
        [Serializable] public sealed class Path { public float[] xz; public float metres; }
        public Path entry, home;
        public float[] park;

        const float Scale=8f, Left=730f, Top=114f;
        static readonly Color Inbound=new Color(.27f,.91f,.76f), Return=new Color(.82f,.66f,1f);

        static Vector2 Project(float x,float z) => new Vector2(Left+(x+21)*Scale,Top-z*Scale);

        static void Block(float x,float y,float w,float h,Color color)
        {
            GUI.color=color;
            GUI.DrawTexture(new Rect(x,y,w,h),Texture2D.whiteTexture);
            GUI.color=Color.white;
        }

        static void Trace(Path path,Color color)
        {
            if(path==null) return;
            for(int i=0;i<path.xz.Length;i+=2) {
                var p=Project(path.xz[i],path.xz[i+1]);
                Block(p.x-1.5f,p.y-1.5f,3,3,color);
            }
        }

        public static bool Draw(DispatchMap route,GUIStyle body,GUIStyle title,ref string x,ref string z)
        {
            GUI.Label(new Rect(Left,14,300,36),"空车路线预检",title);
            GUI.Label(new Rect(Left,54,310,30),"点击通道设置起点，朝向在左侧填写。",body);
            var muted=new Color(.33f,.44f,.53f);
            var grid=new Color(.17f,.24f,.31f);
            var aisle=new Rect(Left+.55f*Scale,Top,33.23f*Scale,25.6f*Scale);
            Block(aisle.x,aisle.y,aisle.width,aisle.height,new Color(.10f,.16f,.21f));
            for(int i=-20;i<=10;i+=5)
                Block(Project(i,0).x,Top,1,aisle.height,grid);
            for(int j=-25;j<=0;j+=5)
                Block(aisle.x,Project(0,j).y,aisle.width,1,grid);
            void Station(float px,float pz,string name,bool bay) {
                var p=Project(px,pz);
                Block(p.x,p.y,bay?94:40,bay?27:34,muted);
                GUI.Label(new Rect(p.x+(bay?29:3),p.y+(bay?0:3),42,27),name,body);
            }
            Station(-18.3f,3.45f,"S01",true);
            Station(-6f,3.45f,"S02",true);
            Station(12.8f,-5.65f,"H03",false);
            Station(12.8f,-10.65f,"H04",false);
            if(route!=null) {
                Trace(route.home,Return);
                Trace(route.entry,Inbound);
                var p=Project(route.park[0],route.park[1]);
                Block(p.x-6,p.y-6,12,12,Return);
                if(route.entry.xz.Length>=2) {
                    var a=Project(route.entry.xz[0],route.entry.xz[1]);
                    Block(a.x-4,a.y-4,8,8,Inbound);
                }
                GUI.contentColor=Inbound;
                GUI.Label(new Rect(Left,338,300,30),$"起点 → 首个货舱     {route.entry.metres:F1} m",body);
                GUI.contentColor=Return;
                GUI.Label(new Rect(Left,374,300,30),$"末仓 → 停车点         {route.home.metres:F1} m",body);
                GUI.contentColor=Color.white;
                GUI.Label(new Rect(Left,419,300,97),"图中为后轴预计路线。车辆起步和末斗卸料后会根据激光定位结果重新规划。",body);
            }
            var e=Event.current;
            if(!GUI.enabled || e.type!=EventType.MouseDown || e.button!=0 || !aisle.Contains(e.mousePosition))
                return false;
            x=FormattableString.Invariant($"{(e.mousePosition.x-Left)/Scale-21:F2}");
            z=FormattableString.Invariant($"{(Top-e.mousePosition.y)/Scale:F2}");
            GUI.FocusControl(null);
            e.Use();
            return true;
        }
    }
}
