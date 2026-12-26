using System;
using System.IO;
using System.Diagnostics;
using System.Threading.Tasks;
using AGXUnity;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace ShantuiYard
{
    // A preview does not arm the machine. No model calls are made from the simulation loop.
    [DefaultExecutionOrder(-30000)]
    public sealed class DispatchPanel : MonoBehaviour
    {
        [Serializable] public sealed class Step {
            public string source, hopper, material;
            public float lane_x, scan_y, dock_x, dock_y, hopper_x, hopper_y;
        }
        [Serializable] sealed class Plan {
            public string version, instruction;
            public Step[] steps;
        }
        YardDriver job;
        string instruction="分别将石头和沙子的物料铲两斗放入对应料仓";
        string status="模型选择顺序和入铲车道，预览确认后发车。";
        string previewPath, commandPath;
        Process model;
        Task<string> stderr;
        Plan plan;
        Font font;
        GUIStyle body, head, input, button;
        public string Approved { get; private set; }
        public Step Current(int cycle) => plan.steps[Mathf.Clamp(cycle-1,0,3)];

        void Awake()
        {
            job=GetComponent<YardDriver>();
            job.enabled=false;
            job.Drive.gameObject.SetActive(false);
            Simulation.Instance.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
            string dir=Path.GetFullPath("Library/ShantuiYard");
            Directory.CreateDirectory(dir);
            previewPath=Path.Combine(dir,"preview-"+Guid.NewGuid().ToString("N")+".json");
            commandPath=Path.Combine(dir,"dispatch.json");
            if(Application.isBatchMode) {
                try {
                    PreviewFile(Environment.GetEnvironmentVariable("YARD_DISPATCH_PLAN"),false);
                    Execute();
                } catch(System.Exception ex) { Debug.LogException(ex); Application.Quit(2); }
            }
        }

        void PreviewFile(string path, bool requireMatch)
        {
            plan=null;
            Approved=null;
            if(string.IsNullOrEmpty(path)||!File.Exists(path))
                throw new IOException("找不到任务文件 "+path);
            if(new FileInfo(path).Length>16384) throw new IOException("任务文件过大");
            string raw=File.ReadAllText(path);
            var data=JsonUtility.FromJson<Plan>(raw);
            if(data==null || data.version!="shantui-yard-v1" || data.steps?.Length!=4 ||
                string.IsNullOrWhiteSpace(data.instruction) || (requireMatch && data.instruction!=instruction))
                throw new InvalidDataException("任务版本、指令或斗数不匹配");
            for(int i=0;i<4;i++) {
                var s=data.steps[i];
                bool rock=s.source=="S01";
                float offset=s.lane_x+(rock?12.3f:0);
                if((!rock && s.source!="S02") || s.hopper!=(rock?"H04":"H03") ||
                    s.material!=(rock?"stone":"sand") || s.scan_y!=-5.58f || s.dock_x!=7 ||
                    s.dock_y!=(rock?-12.8f:-7.8f) || s.hopper_x!=14.5f || s.hopper_y!=s.dock_y ||
                    !(Mathf.Abs((i%2==0?offset-.05f:Mathf.Abs(offset)-2.55f))<.001f) ||
                    (i%2==1 && data.steps[i-1].source!=s.source) ||
                    (i==2 && data.steps[0].source==s.source))
                    throw new InvalidDataException("任务工位或坐标不在允许范围");
            }
            // Pass exactly the previewed bytes to the independent ROS validator.
            Approved=raw;
            plan=data;
            instruction=data.instruction;
            status="已生成四斗任务。坐标单位 m，入铲前再次扫描坡脚。";
        }

        void Execute()
        {
            if(plan==null || instruction!=plan.instruction || job.enabled) return;
            // Set the initial spawn only once, before AGX initializes any vehicle bodies.
            var vehicle=job.Drive.transform;
            var p=vehicle.position;
            p.x=plan.steps[0].lane_x;
            vehicle.position=p;
            vehicle.gameObject.SetActive(true);
            job.enabled=true;
            if(!Application.isBatchMode)
                Simulation.Instance.AutoSteppingMode=Simulation.AutoSteppingModes.FixedUpdate;
        }

        void Generate()
        {
            plan=null;
            Approved=null;
            var start=new ProcessStartInfo("/usr/bin/python3") {
                WorkingDirectory=Path.Combine(Application.dataPath,"control/ShantuiYard/ROS2/src/shantui_agent"),
                Arguments="-B -m shantui_agent --output \""+previewPath+"\"",
                UseShellExecute=false,RedirectStandardInput=true,RedirectStandardError=true,CreateNoWindow=true
            };
            foreach(string key in new[]{"PYTHONHOME","PYTHONPATH","LD_LIBRARY_PATH","LD_PRELOAD"})
                start.EnvironmentVariables.Remove(key);
            var home=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            // Unity Hub can put an older snap wrapper ahead of the user's Codex CLI.
            start.EnvironmentVariables["PATH"]=home+"/.npm-global/bin:"+home+"/.local/bin:/usr/local/bin:"+start.EnvironmentVariables["PATH"];
            start.EnvironmentVariables["PYTHONUTF8"]="1";
            model=Process.Start(start);
            stderr=model.StandardError.ReadToEndAsync();
            model.StandardInput.WriteLine(instruction);
            model.StandardInput.Close();
            status="正在调用 Codex CLI，车辆保持静止…";
        }

        void Update()
        {
            if(model==null || !model.HasExited || !stderr.IsCompleted) return;
            try {
                if(model.ExitCode!=0) throw new IOException("规划失败  "+stderr.Result.Trim());
                PreviewFile(previewPath,true);
            } catch(System.Exception e) { status=e.Message; }
            finally { model.Dispose(); model=null; }
        }

        void OnGUI()
        {
            if(job.enabled) return;
            if(!font) font=Font.CreateDynamicFontFromOSFont(new[]{"Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei","Arial"},18);
            if(body==null) {
                body=new GUIStyle(GUI.skin.label){font=font,fontSize=16,wordWrap=true};
                head=new GUIStyle(body){fontSize=22,fontStyle=FontStyle.Bold};
                button=new GUIStyle(GUI.skin.button){font=font,fontSize=16};
                input=new GUIStyle(GUI.skin.textField){font=font,fontSize=18,alignment=TextAnchor.MiddleLeft};
            }
            Matrix4x4 old=GUI.matrix;
            float k=Mathf.Min(1f,Screen.width/730f,Screen.height/448f);
            GUI.matrix=Matrix4x4.Scale(Vector3.one*k);
            GUI.BeginGroup(new Rect((Screen.width/k-704)/2,(Screen.height/k-420)/2,704,420));
            Color prior=GUI.color;
            GUI.color=new Color(.05f,.09f,.13f,.96f);
            GUI.DrawTexture(new Rect(0,0,704,420),Texture2D.whiteTexture);
            GUI.color=prior;
            GUI.Label(new Rect(22,14,660,38),"山推电缸装载机   /   双料任务调度",head);
            GUI.enabled=model==null;
            string edit=GUI.TextField(new Rect(22,60,660,40),instruction,160,input);
            if(edit!=instruction) { plan=null; Approved=null; instruction=edit; status="指令已改变，请重新生成。"; }
            try {
                if(GUI.Button(new Rect(22,114,185,40),"生成任务预览",button)) Generate();
                if(GUI.Button(new Rect(218,114,185,40),"读取 ROS 2 计划",button)) PreviewFile(commandPath,false);
            } catch(System.Exception e) { status=e.Message; }
            GUI.enabled=plan!=null && model==null;
            if(GUI.Button(new Rect(497,114,185,40),"确认并执行",button)) Execute();
            GUI.enabled=true;
            GUI.contentColor=plan!=null?new Color(.45f,.92f,.76f):Color.white;
            GUI.Label(new Rect(22,170,660,58),status,body);
            GUI.contentColor=Color.white;
            if(plan!=null) {
                GUI.contentColor=new Color(.72f,.79f,.84f);
                Row(222,"斗次","取料舱","入铲扫描位 (X, Z)","接收仓","仓口中心 (X, Z)");
                GUI.contentColor=Color.white;
                for(int i=0;i<4;i++) {
                    var s=plan.steps[i];
                    int row=254+37*i;
                    GUI.color=new Color(.58f,.71f,.82f,i%2==0?.12f:.055f);
                    GUI.DrawTexture(new Rect(22,row,660,33),Texture2D.whiteTexture);
                    GUI.color=prior;
                    Row(row+3,(i+1).ToString(),s.source+(s.source=="S01"?"  碎石":"  干砂"),
                        FormattableString.Invariant($"({s.lane_x:F2}, {s.scan_y:F2})"),s.hopper,
                        FormattableString.Invariant($"({s.hopper_x:F2}, {s.hopper_y:F2})"));
                }
            }
            GUI.EndGroup();
            GUI.matrix=old;
        }

        void Row(int y,string index,string source,string lane,string hopper,string destination)
        {
            GUI.Label(new Rect(32,y,60,28),index,body);
            GUI.Label(new Rect(100,y,105,28),source,body);
            GUI.Label(new Rect(215,y,175,28),lane,body);
            GUI.Label(new Rect(410,y,95,28),hopper,body);
            GUI.Label(new Rect(510,y,168,28),destination,body);
        }

        void OnDestroy()
        {
            if(model!=null) {
                if(!model.HasExited) model.Kill();
                model.Dispose();
            }
            if(font) Destroy(font);
        }
    }
}
