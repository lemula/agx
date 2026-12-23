using System;

namespace TruckControl
{
    [Serializable] public class TruckCommand
    {
        public string id, task, phase, fault;
        public double speed, steering, bed_angle, issued_at, valid_until;
        public bool brake = true, dump_authorized;
    }
    [Serializable] public class CommandFrame
    {
        public string type, session;
        public long sequence, state_sequence;
        public TruckCommand[] commands;
        public int advance_steps;
        public string fixture_load_id, fixture_task;
        public bool fixture_clear_dump;
    }
    [Serializable] public class VehicleState
    {
        public string id, task, interlock;
        public double x, y, yaw, speed, steering, bed_angle, payload_mass, dynamic_mass;
        public bool payload_valid, brake, watchdog, contact_observed;
        public bool automatic;
        public double particle_cohesion, terrain_cohesion, particle_size_scaling;
        public int gear, obstacle_contacts;
    }
    [Serializable] public class Obstacle
    {
        public string id;
        public double xmin, ymin, xmax, ymax;
    }
    [Serializable] public class Station
    {
        public string id;
        public double x, y, yaw;
    }
    [Serializable] public class StateFrame
    {
        public string type = "state", session;
        public long sequence;
        public long last_command_sequence;
        public double time, dt;
        public bool manual_stepping, fixture_enabled;
        public VehicleState[] trucks;
        public Obstacle[] obstacles;
        public Station[] stations;
        public double[] bounds;
        public string material_profile;
        public double fixture_added_mass, fixture_cleared_mass, dynamic_soil_mass;
        public double solid_cargo_mass;
        public EquipmentSignal[] equipment;
        public long operator_sequence;
        public bool operator_paused;
    }
    [Serializable] public class EquipmentSignal
    {
        public string truck_id, task_id, equipment_id;
        public bool load_complete, arm_clear, departure_permit, zone_clear, capacity_available;
    }
}
