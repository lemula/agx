using System;
using System.Diagnostics;
using System.IO;
using LoaderLpv;
using UnityEngine;

namespace ShantuiYard
{
    // Thin adapter. The QP, weights and linearization are shared with the LPV project.
    public sealed class LpvTracker:ITravelTracker
    {
        [Serializable] sealed class Request { public float offset,yaw,gamma; public float[] preview; }
        [Serializable] sealed class Reply { public float v=float.NaN, rate=float.NaN; }
        readonly Process process;
        int hold;
        Vector2 previous;
        public int Solves {get;private set;}

        public LpvTracker()
        {
            string python=LpvSolver.Python;
            if(!File.Exists(python)) throw new FileNotFoundException("Set LPV_PYTHON to the LPV environment",python);
            var start=new ProcessStartInfo(python,"-B -u lane_worker.py") {
                WorkingDirectory=Path.Combine(Application.dataPath,"control/ShantuiYard/Python"),
                UseShellExecute=false,RedirectStandardInput=true,RedirectStandardOutput=true,
                CreateNoWindow=true
            };
            start.EnvironmentVariables.Remove("PYTHONPATH");
            start.EnvironmentVariables.Remove("PYTHONHOME");
            start.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";
            start.EnvironmentVariables["OMP_NUM_THREADS"]="1";
            process=Process.Start(start);
            try {
                if(Read(12000)!="ready") throw new InvalidDataException("LPV initialization failed");
            } catch {Dispose();throw;}
        }
        string Read(int timeout)
        {
            var line=process.StandardOutput.ReadLineAsync();
            if(!line.Wait(timeout)) throw new TimeoutException("LPV deadline missed");
            return line.Result??throw new IOException("LPV worker stopped");
        }

        public Vector2 Track(LaneReference path,ScoopSample m,bool newLeg)
        {
            if(newLeg || hold==0) {
                process.StandardInput.WriteLine(JsonUtility.ToJson(new Request{
                    offset=m.CrossTrack,yaw=m.Yaw,gamma=m.Angle,preview=path.Preview}));
                process.StandardInput.Flush();
                var r=JsonUtility.FromJson<Reply>(Read(200));
                if(r==null || !(Mathf.Abs(r.v)<=2.001f && Mathf.Abs(r.rate)<=.301f))
                    throw new InvalidDataException("Invalid LPV control");
                previous=new Vector2(r.v,r.rate);
                hold=20;
                Solves++;
            }
            hold--;
            return previous;
        }

        public void Dispose()
        {
            try {
                if(!process.HasExited) {
                    process.StandardInput.Close();
                    if(!process.WaitForExit(500)) process.Kill();
                }
            } finally {process.Dispose();}
        }
    }
}
