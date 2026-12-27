using System;
using System.Diagnostics;
using System.IO;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace TruckControl
{
    internal sealed class TruckDemoLauncher : IDisposable
    {
        public string Status { get; private set; } = "";
        Process worker;
        double deadline;
        bool decided;
        string output;
#if UNITY_EDITOR
        bool reloadLocked;
#endif

        public void Update(TruckUnityBridge bridge, bool connected)
        {
            if (worker != null) {
                if (worker.HasExited) {
                    Debug.LogWarning($"卡车控制器已退出 ({worker.ExitCode})，请检查 {output}/launch.log");
                    worker.Dispose();
                    worker = null;
                    Status = "自动控制已退出，请查看 Console";
                }
                else Status = connected ? "本机自动演示已连接" : "正在连接本机 ROS 2";
                return;
            }
            if (decided) return;
            // Give a separately launched gateway priority for this entire Play session.
            if (connected) {
                decided = true;
                Status = "使用外部控制器";
                return;
            }
            string scene = bridge.gameObject.scene.path;
            if (!bridge.AutoStartDemo || Application.platform != RuntimePlatform.LinuxEditor ||
                Application.isBatchMode || bridge.ManualStepping || !bridge.ValidationFixtureEnabled ||
                (scene != "Assets/Scenes/Excavator.unity" && scene != "Assets/Scenes/Excavator_Recovered.unity") ||
                bridge.GetComponent<TruckOperatorPanel>()?.UseOperatorHandshakes == true) {
                decided = true;
                return;
            }
            if (deadline == 0) {
#if UNITY_EDITOR
                // AGX native handles cannot survive an assembly reload in Play mode.
                UnityEditor.EditorApplication.LockReloadAssemblies();
                reloadLocked = true;
#endif
                deadline = Time.realtimeSinceStartupAsDouble + 1.5;
                Status = "等待外部控制器，随后启动本机演示";
            }
            if (Time.realtimeSinceStartupAsDouble < deadline) return;
            decided = true;
            try {
                string folder = Path.Combine(Application.dataPath, "control/truck/ROS2");
                if (!File.Exists("/opt/ros/jazzy/setup.bash") || !File.Exists(Path.Combine(folder, ".install/setup.bash")))
                    throw new FileNotFoundException("请安装 ROS 2 Jazzy 并按卡车 README 构建 ROS2 工作区");
                output = Path.Combine(Path.GetTempPath(), "truck-demo-" + bridge.Session);
                Directory.CreateDirectory(output);
                var start = new ProcessStartInfo("/usr/bin/python3", "-B editor_demo.py " + bridge.Port) {
                    WorkingDirectory = folder, UseShellExecute = false, RedirectStandardInput = true
                };
                foreach (var key in new[] { "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD", "ROS_DISTRO", "AMENT_PREFIX_PATH" })
                    start.EnvironmentVariables.Remove(key);
                start.EnvironmentVariables["TRUCK_DEMO_OUTPUT"] = output;
                worker = Process.Start(start);
                Status = "正在启动本机 ROS 2";
                Debug.Log("卡车演示输出目录 " + output);
            }
            catch (Exception e) {
                Status = "启动失败，请查看 Console";
                Debug.LogWarning("卡车自动演示启动失败 " + e.Message);
            }
        }

        public void Dispose()
        {
#if UNITY_EDITOR
            if (reloadLocked) {
                reloadLocked = false;
                UnityEditor.EditorApplication.UnlockReloadAssemblies();
            }
#endif
            decided = false;
            deadline = 0;
            Status = "";
            if (worker == null) return;
            // Closing the pipe lets the supervisor shut down the whole ROS process group.
            try {
                worker.StandardInput.Close();
                if (!worker.WaitForExit(5500)) Debug.LogWarning("仍在等待卡车控制器退出");
            }
            catch (IOException e) { Debug.LogWarning(e.Message); }
            finally { worker.Dispose(); worker = null; }
        }
    }
}
