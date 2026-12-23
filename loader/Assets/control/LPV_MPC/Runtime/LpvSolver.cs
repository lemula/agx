using System;
using System.Diagnostics;
using System.IO;
using UnityEngine;

namespace LoaderLpv
{
    // A private pipe keeps physics stepping synchronous even in accelerated batch mode.
    public sealed class LpvSolver : IDisposable
    {
        [Serializable]
        sealed class Request
        {
            public int segment, k;
            public float[] pose;
        }

        [Serializable]
        public sealed class Solution
        {
            public float v = float.NaN, rate = float.NaN, distance = float.NaN;
            public float[] goal = null, reference = null;
            public int count = 0;
        }

        readonly Process worker;
        public double LastMs { get; private set; }

        public static string Python => Environment.GetEnvironmentVariable("LPV_PYTHON") ??
            Path.GetFullPath(Path.Combine(Application.dataPath, "../Library/LpvPython/bin/python"));

        readonly double maxSpeed, maxRate;

        public LpvSolver(string route, string mode = "LPV")
        {
            bool fullSize = route == "official" || route == "shantui";
            maxSpeed = fullSize ? 2.001 : .321;
            maxRate = fullSize ? .301 : .251;
            if (!File.Exists(Python)) throw new FileNotFoundException("LPV Python environment missing", Python);
            var info = new ProcessStartInfo(Python, "-B -u worker.py " + route + " " + mode)
            {
                WorkingDirectory = Path.Combine(Application.dataPath,"control/LPV_MPC/Python"),
                UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true,
                RedirectStandardError = true, CreateNoWindow = true
            };
            info.EnvironmentVariables["OPENBLAS_NUM_THREADS"] = "1";
            info.EnvironmentVariables["OMP_NUM_THREADS"] = "1";
            info.EnvironmentVariables.Remove("PYTHONHOME");
            info.EnvironmentVariables.Remove("PYTHONPATH");
            worker = Process.Start(info);
            try
            {
                if (Read(12000) != "ready") throw new InvalidDataException("LPV worker handshake failed");
            }
            catch { Dispose(); throw; }
        }

        string Read(int ms)
        {
            var line = worker.StandardOutput.ReadLineAsync();
            if (!line.Wait(ms)) throw new TimeoutException("LPV solver timeout");
            if (line.Result == null)
                throw new InvalidDataException("LPV solver exited: " + worker.StandardError.ReadToEnd());
            return line.Result;
        }

        public Solution Solve(int segment, int k, float[] pose)
        {
            var timer = Stopwatch.StartNew();
            worker.StandardInput.WriteLine(JsonUtility.ToJson(new Request { segment = segment, k = k, pose = pose }));
            worker.StandardInput.Flush();
            var reply = JsonUtility.FromJson<Solution>(Read(200));
            LastMs = timer.Elapsed.TotalMilliseconds;
            if (reply == null || reply.count <= 0 || reply.goal?.Length != 4 || reply.reference?.Length != 4 ||
                !(Math.Abs(reply.v) <= maxSpeed && Math.Abs(reply.rate) <= maxRate && reply.distance >= 0))
                throw new InvalidDataException("Invalid LPV command");
            return reply;
        }

        public void Dispose()
        {
            try
            {
                if (!worker.HasExited)
                {
                    worker.StandardInput.Close();
                    if (!worker.WaitForExit(500)) worker.Kill();
                }
            }
            finally { worker.Dispose(); }
        }
    }
}
