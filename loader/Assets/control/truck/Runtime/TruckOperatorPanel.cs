using System;
using System.Linq;
using UnityEngine;

namespace TruckControl
{
    /// <summary>Manual equipment handshakes. This panel never creates material or declares an empty bed.</summary>
    public sealed class TruckOperatorPanel : MonoBehaviour
    {
        public bool UseOperatorHandshakes = true;
        public bool ShowPanel = true;
        public bool DumpZoneClear, DumpCapacityAvailable = true;
        public bool[] ArmClear = new bool[2];
        public string[] LoadedTask = new string[2];
        public long OperatorSequence;
        public bool OperatorPaused;
        TruckUnityBridge bridge;

        void Awake(){bridge=GetComponent<TruckUnityBridge>();}

        public EquipmentSignal[] ReadSignals()
        {
            if(!UseOperatorHandshakes || bridge == null)return new EquipmentSignal[0];
            return bridge.Vehicles.Select((v,i)=>{
                var s=v.LastState ?? v.ReadState();
                return new EquipmentSignal{truck_id=v.VehicleId,task_id=s.task,equipment_id="operator_panel",
                    load_complete=!string.IsNullOrEmpty(s.task)&&LoadedTask[i]==s.task,
                    arm_clear=ArmClear[i],departure_permit=ArmClear[i],zone_clear=DumpZoneClear,
                    capacity_available=DumpCapacityAvailable};
            }).ToArray();
        }

        public bool ConfirmLoaded(string id)
        {
            int i=Array.FindIndex(bridge.Vehicles,v=>v.VehicleId==id);
            if(i<0)return false;
            var s=bridge.Vehicles[i].ReadState();
            if(!s.payload_valid || s.payload_mass<=.5 || !s.brake || Math.Abs(s.speed)>.02 || string.IsNullOrEmpty(s.task))return false;
            LoadedTask[i]=s.task;
            return true;
        }

        public void SetPaused(bool paused){OperatorPaused=paused;OperatorSequence++;}

        void OnGUI()
        {
            if(Application.isBatchMode || !ShowPanel || bridge == null || bridge.Vehicles == null)return;
            GUILayout.BeginArea(new Rect(10,10,380,500),GUI.skin.box);
            GUILayout.Label("卡车控制 / "+bridge.NetworkStatus);
            GUILayout.Label("物料："+(bridge.MaterialProfile=="dry_loose_zero_cohesion"?"干燥散料":"场景原物料"));
            if(GUILayout.Button(OperatorPaused?"恢复任务":"暂停任务"))SetPaused(!OperatorPaused);
            if(bridge.Vehicles.Any(v=>!string.IsNullOrEmpty(v.MissionFault)) && GUILayout.Button("确认故障已处理并恢复"))SetPaused(false);
            UseOperatorHandshakes=GUILayout.Toggle(UseOperatorHandshakes,"通过此面板发送设备握手");
            if(UseOperatorHandshakes){
                DumpZoneClear=GUILayout.Toggle(DumpZoneClear,"卸料区及通道已清空");
                DumpCapacityAvailable=GUILayout.Toggle(DumpCapacityAvailable,"卸料区有可用容量");
            }
            for(int i=0;i<bridge.Vehicles.Length;i++){
                var v=bridge.Vehicles[i];var s=v.LastState ?? v.ReadState();
                GUILayout.Label(v.VehicleId+"  "+(s.automatic?"自动":"人工/停用")+"  "+PhaseName(v.MissionPhase));
                GUILayout.Label(string.Format("速度 {0:F2} m/s  载荷 {1:F2} kg  车斗 {2:F1}°",s.speed,s.payload_mass,s.bed_angle*Mathf.Rad2Deg));
                if(!string.IsNullOrEmpty(v.MissionFault))GUILayout.Label("故障："+FaultName(v.MissionFault));
                if(v.enabled && v.Physics.enabled && GUILayout.Button(v.Automatic?"人工接管 "+v.VehicleId:"交回自动 "+v.VehicleId))v.Automatic=!v.Automatic;
                if(UseOperatorHandshakes){
                    ArmClear[i]=GUILayout.Toggle(ArmClear[i],v.VehicleId+" 装载设备臂架已退出");
                    if(GUILayout.Button(v.VehicleId+" 确认本轮装载完成"))ConfirmLoaded(v.VehicleId);
                }
            }
            GUILayout.EndArea();
        }

        static string PhaseName(string phase)
        {
            switch(phase){
                case "WaitLoadingComplete":return "等待装载完成";
                case "ReserveRouteAndDump":return "等待通道与卸料位";
                case "DriveToDumpWaiting":return "运输中";
                case "DriveToDumpApproach":return "调整卸料姿态";
                case "ReverseDockDump":return "倒车进入卸料位";
                case "RaiseAndEmptyBed":return "抬斗卸料";
                case "LowerBed":return "落斗";
                case "ForwardExitDump":return "驶出卸料区";
                case "ReturnToLoadingApproach":return "返回装载区";
                case "ReverseDockLoading":return "倒车进入装载位";
                case "CompleteCycle":return "本轮完成";
                default:return "等待控制系统";
            }
        }

        static string FaultName(string fault)
        {
            if(fault.StartsWith("unloading_timeout"))return "物料未卸空，需处理滞留物料";
            if(fault.StartsWith("terminal_alignment_failed"))return "停车对位失败，请检查进站空间";
            if(fault.StartsWith("global_planning_failed"))return "路线不可达，请检查通道与点位";
            if(fault.StartsWith("navigation_timeout"))return "行驶超时，请检查通道";
            if(fault=="physical_obstacle_contact")return "发生设备碰撞，需检查并重新初始化";
            if(fault=="unity_session_changed")return "仿真会话变化，需重新初始化任务";
            if(fault=="not_at_loading_pose")return "车辆未停在装载位";
            return fault;
        }
    }
}
