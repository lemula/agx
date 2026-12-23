using System;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using AGXUnity;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace LoaderWork
{
    // Optional supervision. The standalone scene does not need a ROS process.
    public sealed class LoaderRosEndpoint : MonoBehaviour
    {
        public LoaderMission Mission;
        public bool RequireExternalReservation;
        public int CommandPort = 15110, FeedbackPort = 15111;
        Socket socket;
        byte[] incoming = new byte[2048];
        EndPoint sender = new IPEndPoint(IPAddress.Loopback, 0);
        IPEndPoint receiver;
        double nextPublish, lastAccepted = double.NegativeInfinity;
        long lastCommand, frame;
        bool granted, needsOperator;
        string session;

        [Serializable]
        sealed class Permission
        {
            public string session;
            public long sequence;
            public bool granted, paused, reset_hold;
        }

        [Serializable]
        sealed class State
        {
            public string session, phase, fault;
            public long frame;
            public double time, bucket_kg, bin_kg;
            public float x, y, z, yaw, speed, articulation, lift_left, lift_right, tilt, bin_top;
            public int completed, contacts;
            public bool brake, busy, waiting, authorized, link_hold, finished;
        }

        static double WallSeconds => Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

        void OnEnable()
        {
            if (Mission == null) return;
            Mission.ExternalReservation = RequireExternalReservation;
            Mission.ReservationGranted = !RequireExternalReservation;
            Mission.Inhibited = RequireExternalReservation;
            session = Guid.NewGuid().ToString("N");
            lastCommand = frame = 0;
            lastAccepted = double.NegativeInfinity;
            granted = needsOperator = false;
            try
            {
                socket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
                socket.Bind(new IPEndPoint(IPAddress.Loopback, CommandPort));
                socket.Blocking = false;
                receiver = new IPEndPoint(IPAddress.Loopback, FeedbackPort);
            }
            catch (SocketException error)
            {
                Debug.LogError($"Loader ROS endpoint: {error.Message}");
                socket?.Dispose();
                socket = null;
            }
        }

        void Update()
        {
            if (socket == null || !Mission.Yard.Vehicle.Ready) return;
            double now = WallSeconds;
            for (int i = 0; i < 16 && socket.Poll(0, SelectMode.SelectRead); i++)
            {
                try
                {
                    int size = socket.ReceiveFrom(incoming, ref sender);
                    var message = JsonUtility.FromJson<Permission>(Encoding.UTF8.GetString(incoming, 0, size));
                    if (message == null || message.session != session || message.sequence <= lastCommand) continue;
                    lastCommand = message.sequence;
                    lastAccepted = now;
                    granted = message.granted;
                    if (message.reset_hold && Mission.Yard.Vehicle.IsBraked &&
                        Mathf.Abs(Mission.Yard.Vehicle.Speed) < .02f)
                        needsOperator = false;
                    if (RequireExternalReservation)
                        Mission.LinkPaused = message.paused;
                }
                catch (ArgumentException) { }
                catch (SocketException) { break; }
            }

            bool live = now - lastAccepted < .3;
            if (RequireExternalReservation)
            {
                if (!live && Mission.HasReservation) needsOperator = true;
                Mission.SetLinkHold(!live || needsOperator || Mission.LinkPaused);
                Mission.ReservationGranted = granted;
            }
            if (now >= nextPublish)
            {
                nextPublish = now + .05;
                Publish();
            }
        }

        void Publish()
        {
            var vehicle = Mission.Yard.Vehicle;
            var pose = Mission.Pose;
            var material = Mission.Material;
            var report = new State
            {
                session = session, frame = ++frame, phase = Mission.Phase, fault = Mission.Fault,
                time = Simulation.Instance.Native.getTimeStamp(), x = pose.Point.x, y = pose.Point.y,
                z = vehicle.RearAxle.position.y, yaw = pose.Yaw, speed = vehicle.Speed,
                articulation = vehicle.Articulation, lift_left = vehicle.LiftLeft.GetCurrentAngle(),
                lift_right = vehicle.LiftRight.GetCurrentAngle(), tilt = vehicle.Tilt,
                bucket_kg = material.Bucket, bin_kg = material.Bin, bin_top = material.BinTop,
                completed = Mission.Completed, contacts = Mission.ObstacleContacts, brake = vehicle.IsBraked,
                busy = Mission.HasReservation, waiting = Mission.Phase == "Reserve",
                authorized = Mission.ReservationGranted, link_hold = Mission.Inhibited, finished = Mission.Finished
            };
            try { socket.SendTo(Encoding.UTF8.GetBytes(JsonUtility.ToJson(report)), receiver); }
            catch (SocketException) { }
        }

        void OnDisable()
        {
            socket?.Dispose();
            socket = null;
            if (RequireExternalReservation && Mission != null) Mission.SetLinkHold(true);
        }
    }
}
