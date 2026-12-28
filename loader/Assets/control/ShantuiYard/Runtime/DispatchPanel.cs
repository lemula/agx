using System;
using System.IO;
using System.Globalization;
using System.Diagnostics;
using System.Threading.Tasks;
using AGXUnity;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace ShantuiYard
{
    // A preview does not arm the machine. ROS handles any later decisions off the physics thread.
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
        string status="支持干砂、碎石，可指定斗数、顺序或交替铲运。";
        const int MaxPlanBytes=8*1024*1024;
        Vector2 previewScroll;
        // Map coordinates of the rear axle. 0 degrees faces +X, 90 faces +Z.
        const string ParkX="-10", ParkZ="-12.8", ParkYaw="0";
        string startX=ParkX, startZ=ParkZ, degrees=ParkYaw;
        public string StartPose { get; private set; }
        public int Count => plan.steps.Length;
        public int RockCount { get; private set; }
        public bool Flexible { get; private set; }
        string agentMode;
        bool agentEnabled;
        public string Agent => agentEnabled ? agentMode : "off";
        string previewPath, commandPath;
        Process model, checker;
        Task<string> output, checkError;
        DispatchMap route;
        string checkedPose;
        float retryAt;
        Task<string> stderr;
        Plan plan;
        Font font;
        GUIStyle body, head, input, button;
        public string Approved { get; private set; }
        public Step Current(int cycle) => plan.steps[cycle-1];

        void Awake()
        {
            job=GetComponent<YardDriver>();
            job.enabled=false;
            job.Drive.gameObject.SetActive(false);
            Simulation.Instance.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
            agentMode=Environment.GetEnvironmentVariable("YARD_AGENT") ?? (Application.isBatchMode ? "off" : "codex");
            agentEnabled=agentMode!="off";
            if(!agentEnabled) agentMode="codex";
            string dir=Path.GetFullPath("Library/ShantuiYard");
            Directory.CreateDirectory(dir);
            previewPath=Path.Combine(dir,"preview-"+Guid.NewGuid().ToString("N")+".json");
            commandPath=Path.Combine(dir,"dispatch.json");
            if(Application.isBatchMode) {
                try {
                    string initial=Environment.GetEnvironmentVariable("YARD_SPAWN");
                    if(!string.IsNullOrEmpty(initial)) {
                        var fields=initial.Split(',');
                        if(fields.Length!=3) throw new InvalidDataException("Expected YARD_SPAWN=X,Z,yaw_degrees");
                        startX=fields[0]; startZ=fields[1]; degrees=fields[2];
                    }
                    PreviewFile(Environment.GetEnvironmentVariable("YARD_DISPATCH_PLAN"),false);
                    Execute();
                } catch(System.Exception ex) { Debug.LogException(ex); Application.Quit(2); }
            }
        }

        void PreviewFile(string path, bool requireMatch)
        {
            plan=null;
            route=null;
            Approved=null;
            if(string.IsNullOrEmpty(path)||!File.Exists(path))
                throw new IOException("找不到任务文件 "+path);
            if(new FileInfo(path).Length>MaxPlanBytes) throw new IOException("任务文件超过 8 MiB，请分批生成");
            string raw=File.ReadAllText(path);
            var data=JsonUtility.FromJson<Plan>(raw);
            if(data==null || data.version!="shantui-yard-v1" || data.steps==null || data.steps.Length<1 ||
                string.IsNullOrWhiteSpace(data.instruction) || (requireMatch && data.instruction!=instruction))
                throw new InvalidDataException("任务版本、指令或斗数不匹配");
            bool seenSand=false, seenGravel=false;
            RockCount=0;
            foreach(var s in data.steps) {
                if(s==null) throw new InvalidDataException("缺少作业步骤");
                bool rock=s.source=="S01";
                float offset=s.lane_x+(rock?12.3f:0);
                bool center=Mathf.Abs(offset-.05f)<.001f;
                bool side=Mathf.Abs(Mathf.Abs(offset)-2.55f)<.001f;
                if((!rock && s.source!="S02") || s.hopper!=(rock?"H04":"H03") ||
                    s.material!=(rock?"stone":"sand") || s.scan_y!=-5.58f || s.dock_x!=7 ||
                    s.dock_y!=(rock?-12.8f:-7.8f) || s.hopper_x!=14.5f || s.hopper_y!=s.dock_y ||
                    (!center && !(side && (rock?seenGravel:seenSand))))
                    throw new InvalidDataException("任务工位或坐标不在允许范围");
                if(rock) { seenGravel=true; RockCount++; } else seenSand=true;
            }
            // Pass exactly the previewed bytes to the independent ROS validator.
            Approved=raw;
            plan=data;
            previewScroll=Vector2.zero;
            instruction=data.instruction;
            InvalidateRoute();
        }

        void InvalidateRoute()
        {
            route=null;
            retryAt=Time.realtimeSinceStartup+.3f;
            if(plan!=null) status=$"已规划 {Count} 斗，正在检查起点和停车路线…";
        }

        string Pose(out float x,out float z,out float yaw)
        {
            float Number(string value) {
                if(!float.TryParse(value,NumberStyles.Float,CultureInfo.InvariantCulture,out float v)
                    || float.IsNaN(v) || float.IsInfinity(v))
                    throw new InvalidDataException("请填写有效的 X、Z 和朝向");
                return v;
            }
            x=Number(startX); z=Number(startZ);
            float angle=Number(degrees);
            if(x<=-20.45f || x>=12.78f || z<=-25.6f || z>=0 || Mathf.Abs(angle)>360f)
                throw new InvalidDataException("起点应在行车通道内，朝向范围为 −360° 至 360°");
            yaw=Mathf.DeltaAngle(0,angle)*Mathf.Deg2Rad;
            return FormattableString.Invariant($"{x:R},{z:R},{yaw:R}");
        }

        void Execute()
        {
            if(plan==null || instruction!=plan.instruction || job.enabled) return;
            if(Agent!="off" && Agent!="codex" && Agent!="rules")
                throw new InvalidDataException("Expected YARD_AGENT=codex, rules or off");
            // ROS validates the complete instruction. The driver independently
            // pins the first bay, fixed orders and each material's total quota.
            var text=instruction.Replace(" ","");
            Flexible=agentEnabled && RockCount>0 && RockCount<Count &&
                System.Text.RegularExpressions.Regex.IsMatch(text,"顺序不限|顺序自定|自[行由](安排|选择|决定)顺序") &&
                !System.Text.RegularExpressions.Regex.IsMatch(text,"交替|轮流|轮换|交错");
            StartPose=Pose(out float x,out float z,out float yaw);
            if(!Application.isBatchMode && (route==null || checkedPose!=StartPose))
                throw new InvalidOperationException("请等待当前起点通过路线预检");
            // Only place the uninitialized rigid assembly once. No dependence on
            // the selected source and no runtime correction using this transform.
            var vehicle=job.Drive.transform;
            var rear=job.Drive.Rear;
            Vector3 facing=new Vector3(Mathf.Cos(yaw),0,Mathf.Sin(yaw));
            float rotation=Vector3.SignedAngle(Vector3.ProjectOnPlane(rear.forward,Vector3.up),facing,Vector3.up);
            vehicle.RotateAround(rear.position,Vector3.up,rotation);
            vehicle.position+=new Vector3(x-rear.position.x,0,z-rear.position.z);
            vehicle.gameObject.SetActive(true);
            job.enabled=true;
            if(!Application.isBatchMode)
                Simulation.Instance.AutoSteppingMode=Simulation.AutoSteppingModes.FixedUpdate;
        }

        // Run a local, read-only preview. Editing the pose never calls Codex.
        void CheckRoute()
        {
            try {
                if(checker==null) {
                    if(plan==null || route!=null || Time.realtimeSinceStartup<retryAt) return;
                    retryAt=float.PositiveInfinity;
                    checkedPose=Pose(out _,out _,out _);
                    string src=Path.Combine(Application.dataPath,"control/ShantuiYard/ROS2/src");
                    var start=Python(src,"-B -m shantui_yard.preflight");
                    start.RedirectStandardOutput=true;
                    start.EnvironmentVariables["PYTHONPATH"]=string.Join(":",Array.ConvertAll(
                        new[]{"shantui_yard","shantui_agent","shantui_planning","shantui_scoop","shantui_perception"},
                        pkg=>Path.Combine(src,pkg)));
                    start.EnvironmentVariables["YARD_START_POSE"]=checkedPose;
                    checker=Process.Start(start);
                    output=checker.StandardOutput.ReadToEndAsync();
                    checkError=checker.StandardError.ReadToEndAsync();
                    checker.StandardInput.Write(Approved);
                    checker.StandardInput.Close();
                    return;
                }
                if(!checker.HasExited || !output.IsCompleted || !checkError.IsCompleted) return;
                int exit=checker.ExitCode;
                checker.Dispose();
                checker=null;
                if(plan==null || !float.IsPositiveInfinity(retryAt)) return;
                if(exit!=0) {
                    string reason=checkError.Result.Trim();
                    status=reason.Contains("transit") ? "当前起点或路线净空不足，请移至通道内或调整朝向。" : reason;
                    return;
                }
                route=JsonUtility.FromJson<DispatchMap>(output.Result);
                if(route?.entry?.xz==null || route.home?.xz==null || route.park?.Length!=3)
                    throw new InvalidDataException("本地路线预检响应无效");
                status=$"计划 {Count} 斗，雷达逐斗测量。完成或仓满后返回 ({route.park[0]}, {route.park[1]})。";
            } catch(System.Exception e) {
                route=null;
                if(checker!=null) { checker.Dispose(); checker=null; }
                status=e.Message;
            }
        }

        void Generate()
        {
            plan=null;
            route=null;
            Approved=null;
            var start=Python(Path.Combine(Application.dataPath,"control/ShantuiYard/ROS2/src/shantui_agent"),
                "-B -m shantui_agent --output \""+previewPath+"\"");
            model=Process.Start(start);
            stderr=model.StandardError.ReadToEndAsync();
            model.StandardInput.WriteLine(instruction);
            model.StandardInput.Close();
            status="正在调用 Codex CLI，车辆保持静止…";
        }

        static ProcessStartInfo Python(string folder,string arguments)
        {
            var start=new ProcessStartInfo("/usr/bin/python3") {
                WorkingDirectory=folder,Arguments=arguments,
                UseShellExecute=false,RedirectStandardInput=true,RedirectStandardError=true,CreateNoWindow=true
            };
            foreach(string key in new[]{"PYTHONHOME","PYTHONPATH","LD_LIBRARY_PATH","LD_PRELOAD"})
                start.EnvironmentVariables.Remove(key);
            ConfigurePath(start);
            start.EnvironmentVariables["PYTHONUTF8"]="1";
            return start;
        }

        internal static void ConfigurePath(ProcessStartInfo start)
        {
            var home=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            // Unity Hub can put an older snap wrapper ahead of the user's Codex CLI.
            start.EnvironmentVariables["PATH"]=home+"/.npm-global/bin:"+home+"/.local/bin:/usr/local/bin:"+start.EnvironmentVariables["PATH"];
        }

        void Update()
        {
            if(job.enabled || Application.isBatchMode) return;
            CheckRoute();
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
            float k=Mathf.Min(1f,Screen.width/1076f,Screen.height/596f);
            GUI.matrix=Matrix4x4.Scale(Vector3.one*k);
            GUI.BeginGroup(new Rect((Screen.width/k-1050)/2,(Screen.height/k-568)/2,1050,568));
            Color prior=GUI.color;
            GUI.color=new Color(.05f,.09f,.13f,.96f);
            GUI.DrawTexture(new Rect(0,0,1050,568),Texture2D.whiteTexture);
            GUI.color=prior;
            GUI.Label(new Rect(22,14,415,38),"山推电缸装载机   /   自主铲运调度",head);
            GUI.enabled=model==null && checker==null;
            agentEnabled=GUI.Toggle(new Rect(447,14,235,36),agentEnabled,
                (agentMode=="rules" ? "规则闭环" : "大模型闭环")+(agentEnabled ? "    已开启" : "    已关闭"),button);
            job.Rig.CrossTraffic=GUI.Toggle(new Rect(730,516,300,36),job.Rig.CrossTraffic,
                job.Rig.CrossTraffic ? "动态托盘横穿    已开启" : "动态托盘横穿    已关闭",button);
            string oldX=startX, oldZ=startZ, oldYaw=degrees;
            DispatchMap.Draw(route,body,head,ref startX,ref startZ);
            string edit=GUI.TextField(new Rect(22,60,660,40),instruction,160,input);
            if(edit!=instruction) { plan=null; route=null; Approved=null; instruction=edit; status="指令已改变，请重新生成。"; }
            GUI.Label(new Rect(22,109,105,30),"起点 X (m)",body);
            startX=GUI.TextField(new Rect(112,106,82,34),startX,12,input);
            GUI.Label(new Rect(209,109,62,30),"Z (m)",body);
            startZ=GUI.TextField(new Rect(262,106,82,34),startZ,12,input);
            GUI.Label(new Rect(361,109,75,30),"朝向 (°)",body);
            degrees=GUI.TextField(new Rect(431,106,82,34),degrees,12,input);
            if(GUI.Button(new Rect(529,106,153,34),"从停车点出发",button)) {
                startX=ParkX; startZ=ParkZ; degrees=ParkYaw;
            }
            if(startX!=oldX || startZ!=oldZ || degrees!=oldYaw) InvalidateRoute();
            GUI.Label(new Rect(22,146,660,30),"以后轴为准，0° 朝 +X，90° 朝 +Z。只允许在无障碍通道内起步。",body);
            try {
                if(GUI.Button(new Rect(22,182,185,40),"生成任务预览",button)) Generate();
                if(GUI.Button(new Rect(218,182,185,40),"读取 ROS 2 计划",button)) PreviewFile(commandPath,false);
                GUI.enabled=plan!=null && route!=null && model==null && checker==null;
                if(GUI.Button(new Rect(497,182,185,40),"确认并执行",button)) Execute();
            } catch(System.Exception e) { status=e.Message; }
            GUI.enabled=true;
            GUI.contentColor=plan!=null?new Color(.45f,.92f,.76f):Color.white;
            string hint=agentEnabled ? "“顺序不限”允许首斗后按仓重调序，其余任务保持预览顺序。" :
                "已关闭闭环调度，车辆按预览顺序执行。";
            GUI.Label(new Rect(22,231,660,56),status+(route!=null || status.Length<=40 ? "\n"+hint : ""),body);
            GUI.contentColor=Color.white;
            if(plan!=null) {
                GUI.contentColor=new Color(.72f,.79f,.84f);
                Row(290,"斗次","取料舱","扫描参考位 (X, Z)","接收仓","仓口中心 (X, Z)");
                GUI.contentColor=Color.white;
                // Virtualize the preview: a long job should not draw every load each frame.
                const int pitch=37, height=226;
                previewScroll=GUI.BeginScrollView(new Rect(0,322,704,height),previewScroll,
                    new Rect(0,0,682,pitch*Count));
                int first=Mathf.Max(0,Mathf.FloorToInt(previewScroll.y/pitch));
                int last=Mathf.Min(Count,Mathf.CeilToInt((previewScroll.y+height)/pitch));
                for(int i=first;i<last;i++) {
                    var s=plan.steps[i];
                    int row=pitch*i;
                    GUI.color=new Color(.58f,.71f,.82f,i%2==0?.12f:.055f);
                    GUI.DrawTexture(new Rect(22,row,660,33),Texture2D.whiteTexture);
                    GUI.color=prior;
                    Row(row+3,(i+1).ToString(),s.source+(s.source=="S01"?"  碎石":"  干砂"),
                        FormattableString.Invariant($"({s.lane_x:F2}, {s.scan_y:F2})"),s.hopper,
                        FormattableString.Invariant($"({s.hopper_x:F2}, {s.hopper_y:F2})"));
                }
                GUI.EndScrollView();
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
            if(checker!=null) { if(!checker.HasExited) checker.Kill(); checker.Dispose(); }
            if(font) Destroy(font);
        }
    }
}
