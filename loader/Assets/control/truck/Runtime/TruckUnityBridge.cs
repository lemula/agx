using System;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using AGXUnity;
using UnityEngine;
using AGXUnity.Utils;
using Exception = System.Exception;
using Math = System.Math;

namespace TruckControl
{
    /// <summary>Loopback newline-delimited JSON. Unity/AGX APIs are only used on the main thread.</summary>
    public sealed class TruckUnityBridge : MonoBehaviour
    {
        public int Port = 15100;
        public TruckVehicleAdapter[] Vehicles;
        public TruckStation[] Stations;
        public GameObject[] Equipment;
        public double[] MapBounds = { -16.15, -4.68, 2.35, 1.72 };
        public bool ManualStepping, ValidationFixtureEnabled;
        [Tooltip("Start the local ROS 2 dry-material demo on Play when no external gateway connects.")]
        public bool AutoStartDemo = true;
        public string MaterialProfile = "scene_original";
        public double FixtureAddedMass, FixtureClearedMass;
        public int StepsPerCommand = 5;
        public string Session, NetworkStatus = "stopped";
        public long StateSequence, CommandSequence;
        public int RejectedFrames;
        readonly Queue<string> incoming = new Queue<string>();
        readonly Dictionary<string, string> seededTasks = new Dictionary<string, string>();
        TcpListener listener;
        TcpClient client;
        bool running;
        string latestSnapshot, outgoing;
        readonly byte[] receiveBuffer = new byte[16384];
        readonly char[] receiveCharacters = new char[16384];
        readonly Decoder decoder = Encoding.UTF8.GetDecoder();
        readonly StringBuilder receiveText = new StringBuilder();
        byte[] sending;
        int sendOffset;
        double lastSentAt;
        static double WallTime { get { return System.Diagnostics.Stopwatch.GetTimestamp()/(double)System.Diagnostics.Stopwatch.Frequency; } }
        Simulation simulation;
        double lastPublished = -1;
        Renderer[][] equipmentRenderers;
        AGXUnity.Collide.Box[] staticBoxes;
        Renderer[] rampRenderers;
        TruckOperatorPanel operatorPanel;
        readonly TruckDemoLauncher launcher = new TruckDemoLauncher();
        public string DemoStatus => launcher.Status;

        void Start()
        {
            Application.runInBackground = true;
            Session = Guid.NewGuid().ToString("N");
            operatorPanel=GetComponent<TruckOperatorPanel>() ?? gameObject.AddComponent<TruckOperatorPanel>();
            simulation = Simulation.Instance.GetInitialized<Simulation>();
            if (ManualStepping) {
                simulation.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
                simulation.TimeStep = .01f;
            }
            equipmentRenderers = Equipment.Select(g => g.GetComponentsInChildren<Renderer>()).ToArray();
            staticBoxes = UnityEngine.Object.FindObjectsOfType<AGXUnity.Collide.Box>()
                .Where(b => b.enabled && b.gameObject.activeInHierarchy && b.name != "Ground" &&
                    b.GetComponentInParent<AGXUnity.RigidBody>() == null && b.GetComponentInParent<TruckVehicleAdapter>() == null).ToArray();
            var ramp = GameObject.Find("AccessRamp");
            rampRenderers = ramp == null ? new Renderer[0] : ramp.GetComponentsInChildren<Renderer>();
            simulation.StepCallbacks.PostStepForward += AfterStep;
            running = true;
            try {
                listener = new TcpListener(IPAddress.Loopback, Port);
                listener.Start(1);
                NetworkStatus = "listening";
            }
            catch (Exception e) { running=false; NetworkStatus=e.Message; Debug.LogError(e); }
        }

        void Disconnect()
        {
            if (client != null) client.Close();
            client=null;
            incoming.Clear(); receiveText.Clear(); decoder.Reset();
            sending=null; outgoing=null; sendOffset=0;
        }

        // A single main-thread owner handles nonblocking socket I/O and AGX stepping.
        // Reconnection resends an immutable observation without changing its sequence.
        void PumpNetwork()
        {
            try {
                if (client == null) {
                    if (!listener.Pending()) return;
                    client=listener.AcceptTcpClient();
                    client.NoDelay=true;
                    client.Client.Blocking=false;
                    NetworkStatus="connected";
                    if (latestSnapshot == null) Publish();
                    else outgoing=latestSnapshot;
                }
                for (int read=0; read<4 && client.Client.Poll(0,SelectMode.SelectRead); ++read) {
                    int count=client.Client.Receive(receiveBuffer);
                    if (count==0) { Disconnect(); NetworkStatus="listening"; return; }
                    int decoded=decoder.GetChars(receiveBuffer,0,count,receiveCharacters,0,false);
                    receiveText.Append(receiveCharacters,0,decoded);
                    if (receiveText.Length>262144) throw new System.IO.IOException("frame too large");
                    int newline;
                    while ((newline=receiveText.ToString().IndexOf('\n'))>=0) {
                        string line=receiveText.ToString(0,newline);
                        receiveText.Remove(0,newline+1);
                        if (incoming.Count>=128) throw new System.IO.IOException("command queue full");
                        incoming.Enqueue(line);
                    }
                }
                if (outgoing==null && sending==null && latestSnapshot!=null && WallTime-lastSentAt>.1)
                    outgoing=latestSnapshot;
                FlushNetwork();
            }
            catch (SocketException e) when (e.SocketErrorCode==SocketError.WouldBlock) { }
            catch (Exception e) { Disconnect(); NetworkStatus="disconnected: "+e.GetType().Name; }
        }

        void FlushNetwork()
        {
            if (client==null) return;
            try {
                // Preserve partially written frames; only replace a snapshot not yet started.
                for (int attempt=0; attempt<4; ++attempt) {
                    if (sending==null) {
                        if (outgoing==null) return;
                        sending=Encoding.UTF8.GetBytes(outgoing+"\n");
                        outgoing=null; sendOffset=0;
                    }
                    int count=client.Client.Send(sending,sendOffset,sending.Length-sendOffset,SocketFlags.None);
                    if(count==0)throw new System.IO.IOException("peer disconnected");
                    sendOffset+=count;
                    if(sendOffset==sending.Length){sending=null;lastSentAt=WallTime;}
                    else return;
                }
            }
            catch (SocketException e) when (e.SocketErrorCode==SocketError.WouldBlock) { }
            catch (Exception e) { Disconnect(); NetworkStatus="disconnected: "+e.GetType().Name; }
        }

        void Update()
        {
            if (simulation == null || !running) return;
            PumpNetwork();
            launcher.Update(this, client != null);
            while (incoming.Count>0) {
                string json=incoming.Dequeue();
                CommandFrame packet;
                try { packet = JsonUtility.FromJson<CommandFrame>(json); }
                catch { RejectedFrames++; continue; }
                if (packet == null || packet.type != "command" || packet.session != Session ||
                    packet.sequence <= CommandSequence) { RejectedFrames++; continue; }
                // Lockstep validation cannot advance with a command based on an older observation.
                if (ManualStepping && packet.state_sequence != StateSequence) {
                    RejectedFrames++; outgoing=latestSnapshot; continue;
                }
                CommandSequence = packet.sequence;
                if (packet.commands != null)
                    foreach (var command in packet.commands) {
                        var vehicle = Vehicles.FirstOrDefault(v => v.VehicleId == command.id);
                        if (vehicle != null) vehicle.Accept(command);
                    }
                if (ValidationFixtureEnabled && !string.IsNullOrEmpty(packet.fixture_load_id))
                    SeedFixtureCargo(packet.fixture_load_id, packet.fixture_task);
                if (ValidationFixtureEnabled && packet.fixture_clear_dump) ClearFixtureDumpArea();
                if (ManualStepping && packet.advance_steps > 0) {
                    int steps = Math.Min(Math.Min(packet.advance_steps, StepsPerCommand), 10);
                    for (int i = 0; i < steps; ++i) simulation.DoStep();
                    Publish();
                }
            }
            FlushNetwork();
        }

        void AfterStep()
        {
            CheckVehicleContacts();
            if (!ManualStepping && simulation.Native.getTimeStamp() - lastPublished >= 0.019)
                Publish();
        }

        public void Publish()
        {
            if (Vehicles.Any(v => v.RearAxle == null || v.Physics.Chassis.Native == null)) return;
            staticBoxes = UnityEngine.Object.FindObjectsOfType<AGXUnity.Collide.Box>()
                .Where(b => b.enabled && b.gameObject.activeInHierarchy && b.name != "Ground" &&
                    b.GetComponentInParent<AGXUnity.RigidBody>() == null && b.GetComponentInParent<TruckVehicleAdapter>() == null).ToArray();
            lastPublished = simulation.Native.getTimeStamp();
            var obstacles = new List<Obstacle>();
            foreach (var box in staticBoxes) {
                Bounds b = new Bounds(box.transform.position, Vector3.zero);
                for (int x = -1; x <= 1; x += 2)
                    for (int y = -1; y <= 1; y += 2)
                        for (int z = -1; z <= 1; z += 2)
                            b.Encapsulate(box.transform.TransformPoint(Vector3.Scale(box.HalfExtents, new Vector3(x,y,z))));
                obstacles.Add(ToObstacle("static/" + box.name, b));
            }
            foreach (var r in rampRenderers) obstacles.Add(ToObstacle("static/AccessRamp", r.bounds));
            for (int i = 0; i < Equipment.Length; ++i) {
                var renderers = equipmentRenderers[i].Where(r => r != null && r.enabled && r.gameObject.activeInHierarchy).ToArray();
                if (renderers.Length == 0) continue;
                Bounds b = renderers[0].bounds;
                foreach (var r in renderers.Skip(1)) b.Encapsulate(r.bounds);
                obstacles.Add(new Obstacle { id = Equipment[i].name, xmin = b.min.z, xmax = b.max.z,
                    ymin = -b.max.x, ymax = -b.min.x });
            }
            double dynamicMass = AppendSoilObstacles(obstacles);
            var frame = new StateFrame {
                session = Session, sequence = ++StateSequence, last_command_sequence=CommandSequence, time = lastPublished,
                dt = simulation.TimeStep, manual_stepping = ManualStepping,
                fixture_enabled = ValidationFixtureEnabled, bounds = MapBounds,
                trucks = Vehicles.Select(v => v.ReadState()).ToArray(),
                obstacles = obstacles.ToArray(), stations = Stations.Select(s => s.Read()).ToArray(),
                material_profile = MaterialProfile, fixture_added_mass = FixtureAddedMass,
                fixture_cleared_mass = FixtureClearedMass,
                dynamic_soil_mass = dynamicMass, equipment=operatorPanel.ReadSignals(),
                solid_cargo_mass=Vehicles.Sum(v=>v.Physics.CargoTerrain.Native.calculateTotalSolidMass()),
                operator_sequence=operatorPanel.OperatorSequence,operator_paused=operatorPanel.OperatorPaused
            };
            latestSnapshot=JsonUtility.ToJson(frame);
            outgoing=latestSnapshot;
        }

        static Obstacle ToObstacle(string id, Bounds b)
        {
            return new Obstacle { id=id, xmin=b.min.z, xmax=b.max.z, ymin=-b.max.x, ymax=-b.min.x };
        }

        // The terrain solver can rebuild contacts during a step. Only inspect the
        // current space after solving, never a cached pre-solve geometry pointer.
        void CheckVehicleContacts()
        {
            var contacts = simulation.Native.getSpace().getGeometryContacts();
            var map = simulation.ContactCallbacks;
            for (int i = 0; i < contacts.Count; ++i) {
                var contact = contacts[i];
                if (contact.isEnabled()) {
                    var first = contact.geometry(0);
                    var second = contact.geometry(1);
                    var a = map.GetComponent(first);
                    var b = map.GetComponent(second);
                    first?.ReturnToPool();
                    second?.ReturnToPool();
                    CheckPair(a, b);
                }
                contact.ReturnToPool();
            }
        }

        void CheckPair(Component first, Component second)
        {
            var a = first != null ? first.GetComponentInParent<TruckVehicleAdapter>() : null;
            var b = second != null ? second.GetComponentInParent<TruckVehicleAdapter>() : null;
            if (a != null) a.ContactObserved = true;
            if (b != null) b.ContactObserved = true;
            if (a == b) return;
            if (a != null && IsObstacle(second, b)) RecordContact(a, first, second);
            if (b != null && IsObstacle(first, a)) RecordContact(b, second, first);
        }

        static void RecordContact(TruckVehicleAdapter vehicle, Component part, Component other)
        {
            if (++vehicle.ObstacleContacts != 1) return;
            Debug.LogWarning($"[TruckContact] {vehicle.VehicleId}/{part.name} hit {other.transform.root.name}/{other.name}", vehicle);
        }

        bool IsObstacle(Component other, TruckVehicleAdapter truck)
        {
            if (truck != null) return true;
            if (other == null) return false;
            return (other is AGXUnity.Collide.Shape && other.GetComponentInParent<AGXUnity.RigidBody>() == null &&
                    other.name != "Ground" && !(other is AGXUnity.Model.DeformableTerrainBase)) ||
                    Equipment.Any(g => other.transform.IsChildOf(g.transform));
        }

        public bool SeedFixtureCargo(string id, string task)
        {
            if (!ValidationFixtureEnabled || string.IsNullOrEmpty(task)) return false;
            var vehicle = Vehicles.FirstOrDefault(v => v.VehicleId == id);
            if (vehicle == null || (seededTasks.ContainsKey(id) && seededTasks[id] == task)) return false;
            var station = Stations.First(s => s.StationId == id + "/load");
            if (Vector3.Distance(vehicle.RearAxle.position, station.transform.position) > 0.08 ||
                Mathf.Abs(vehicle.Speed) > 0.02 || !vehicle.Physics.Brake ||
                vehicle.Physics.BedHinge.GetCurrentAngle() > 0.04) return false;
            var cargo = vehicle.Physics.CargoTerrain;
            var heights = new float[6, 8];
            double before=cargo.Native.calculateTotalSolidMass();
            for (int y = 0; y < 6; ++y)
                for (int x = 0; x < 8; ++x) heights[y, x] = cargo.GetHeight(4+x,3+y)+0.06f;
            cargo.SetHeights(4, 3, heights);
            FixtureAddedMass += cargo.Native.calculateTotalSolidMass()-before;
            seededTasks[id] = task;
            return true;
        }

        double AppendSoilObstacles(List<Obstacle> obstacles)
        {
            var particles=Vehicles[0].Physics.CargoTerrain.GetParticles();
            double mass=0;
            var cells=new Dictionary<string,Bounds>();
            for(uint i=0;particles!=null&&i<particles.size();++i){
                var particle=particles.at(i);
                mass+=particle.getMass();
                var p=particle.getPosition().ToHandedVector3();
                if(p.z > -13.2f)continue;
                float radius=(float)particle.getRadius();
                // Filter material currently inside/under a vehicle, including its 10 cm safety tube.
                bool vehicleMaterial=Vehicles.Any(v=>{
                    var q=v.RearAxle.InverseTransformPoint(p);
                    return q.z >= -.50f-radius && q.z <= .86f+radius && Mathf.Abs(q.x)<=.45f+radius;
                });
                if(vehicleMaterial)continue;
                string key=Mathf.FloorToInt(p.x/.05f)+":"+Mathf.FloorToInt(p.z/.05f);
                var b=new Bounds(p,Vector3.one*(2*radius));
                if(cells.ContainsKey(key)){var merged=cells[key];merged.Encapsulate(b);cells[key]=merged;}
                else cells[key]=b;
            }
            foreach(var cell in cells)obstacles.Add(ToObstacle("soil/"+cell.Key,cell.Value));
            return mass;
        }

        void ClearFixtureDumpArea()
        {
            // This models a test-fixture sink, not an autonomous loader action.
            if(Vehicles.Any(v=>v.RearAxle.position.z < -12.7f))return;
            var soil=Vehicles[0].Physics.CargoTerrain.GetSoilSimulationInterface();
            var particles=soil.getSoilParticles();
            for(int i=(int)particles.size()-1;i>=0;--i){
                var p=particles.at((uint)i);
                var pos=p.getPosition().ToHandedVector3();
                if(pos.z < -13.2f && pos.y < .4f){
                    FixtureClearedMass+=p.getMass();
                    soil.removeSoilParticle(p);
                }
            }
        }

        void OnDisable() => launcher.Dispose();

        void OnDestroy()
        {
            running = false;
            if (simulation != null) {
                simulation.StepCallbacks.PostStepForward -= AfterStep;
            }
            Disconnect();
            if (listener != null) listener.Stop();
        }
    }
}
