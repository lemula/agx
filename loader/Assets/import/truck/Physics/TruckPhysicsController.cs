using System;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

/// <summary>AGX two-body tires, geared rear drivetrain, Ackermann steering and hydraulic tipping.</summary>
[DisallowMultipleComponent]
public sealed class TruckPhysicsController : ScriptComponent
{
    public Constraint[] WheelHinges = new Constraint[4]; // front left/right, rear left/right
    public Constraint[] SteeringHinges = new Constraint[2];
    public Constraint[] TipCylinders = new Constraint[2];
    public Constraint BedHinge;
    public AGXUnity.RigidBody Chassis;
    public MovableTerrain CargoTerrain;
    public DeformableTerrainFailureVolume DumpFailureVolume;
    public ContactMaterial[] ContactMaterials = new ContactMaterial[0];
    public float WheelBase = 0.508f;
    public float FrontTrack = 0.510f;
    public float TireRadius = 0.149384f;

    [Header("Commands")]
    public bool KeyboardInput = true;
    [Range(-1, 1)] public float Drive;
    [Range(-1, 1)] public float Steer;
    [Range(-1, 1)] public float Tip;
    public bool Brake;
    [Range(0, 9)] public int Gear = 2; // reverse, neutral, eight forward gears
    public bool LockDifferential;

    [Header("Scaled simulation tuning")]
    public float MaxEngineTorque = 25;
    public float MaxEngineRPM = 1800;
    public float EngineDirection = 1;
    public float ShaftInertia = 0.004f;
    public float BrakeTorque = 350;
    public float MaxSteeringDegrees = 25;
    public float SteeringRate = 0.6f;
    public float TipSpeed = 0.05f;
    public float DumpThreshold = 0.2f;

    public float MotorRPM { get; private set; }
    public float TireSpeed { get; private set; }
    public bool IsDumping { get; private set; }
    // A single autonomous adapter may supply commands immediately before the AGX step.
    public event Action BeforeApplyControls;
    public float SteeringAngleRadians { get { return steeringAngle; } }
    public agxPowerLine.PowerLine PowerLine { get; private set; }
    private agx.Hinge motorHinge;
    private agxDriveTrain.DryClutch clutch;
    private agxDriveTrain.GearBox gearbox;
    private agxDriveTrain.Differential differential;
    private Simulation simulation;
    private float engineRPM;
    private float steeringAngle;
    private bool subscribed;
    private string internalCollisionTag;

    protected override void OnAwake()
    {
        foreach (var material in ContactMaterials)
            if (material != null)
                ContactMaterialManager.Instance.Add(material);
        var tag = "TruckInternal_" + GetInstanceID();
        internalCollisionTag = tag;
        var groups = GetComponent<CollisionGroups>() ?? gameObject.AddComponent<CollisionGroups>();
        groups.AddGroup(tag, true);
        CollisionGroupsManager.Instance.SetEnablePair(tag, tag, false);
    }

    protected override bool Initialize()
    {
        var constraints = WheelHinges.Concat(SteeringHinges).Concat(TipCylinders)
            .Concat(new[] { BedHinge }).ToArray();
        if (WheelHinges.Length != 4 || SteeringHinges.Length != 2 || TipCylinders.Length != 2 ||
            Chassis == null || constraints.Any(c => c == null)) {
            Debug.LogError("TruckPhysicsController: incomplete actuator configuration.", this);
            return false;
        }
        simulation = Simulation.Instance.GetInitialized<Simulation>();
        foreach (var constraint in constraints)
            if (constraint.GetInitialized<Constraint>() == null)
                return false;
        GetComponent<CollisionGroups>().GetInitialized<CollisionGroups>();
        CollisionGroupsManager.Instance.GetInitialized<CollisionGroupsManager>();
        foreach (var material in ContactMaterials)
            if (material != null)
                simulation.Native.getMaterialManager().add(material.GetInitialized<ContactMaterial>().Native);
        if (CargoTerrain != null) {
            CargoTerrain.GetInitialized<MovableTerrain>();
            // CollisionGroups' terrain search only includes DeformableTerrain,
            // so the moving cargo heightfield must receive its instance tag explicitly.
            new CollisionGroupEntry { Tag = internalCollisionTag }.AddTo(CargoTerrain.Native.getGeometry());
            // Only this truck's cargo terrain is affected by its dumping volume.
            DumpFailureVolume.AddAllTerrainsOnStart = false;
            DumpFailureVolume.Add(CargoTerrain);
            DumpFailureVolume.GetInitialized<DeformableTerrainFailureVolume>();
            DumpFailureVolume.enabled = false;
        }
        CreateDrivetrain();
        Subscribe();
        return true;
    }

    private void CreateDrivetrain()
    {
        PowerLine = new agxPowerLine.PowerLine();
        simulation.Native.add(PowerLine);
        var motorShaft = new agxDriveTrain.Shaft();
        motorShaft.setInertia(ShaftInertia);
        var frame = new agx.Frame();
        frame.setLocalRotate(new agx.Quat(agx.Vec3.Z_AXIS(), motorShaft.getRotationalDimension().getWorldDirection()));
        motorHinge = new agx.Hinge(motorShaft.getRotationalDimension().getOrReserveBody(), frame);
        motorHinge.getMotor1D().setEnable(true);
        motorHinge.getMotor1D().setSpeed(0);
        simulation.Native.add(motorHinge);
        clutch = new agxDriveTrain.DryClutch();
        clutch.setDisengageTimeConstant(0.5);
        clutch.setTorqueCapacity(MaxEngineTorque * 2);
        clutch.setAutoLock(true);
        var input = new agxDriveTrain.Shaft();
        var output = new agxDriveTrain.Shaft();
        input.setInertia(ShaftInertia);
        output.setInertia(ShaftInertia);
        gearbox = new agxDriveTrain.GearBox();
        // Ratios match the reference BedTruck, including reverse and neutral.
        gearbox.setGearRatios(new agx.RealVector(new double[] { -3.3, 0, 9.42, 6.28, 4.2, 3.34, 2.58, 2.0, 1.68, 1.34 }));
        differential = new agxDriveTrain.Differential();
        differential.setGearRatio(3.21);
        var left = new agxPowerLine.RotationalActuator(WheelHinges[2].Native.asHinge());
        var right = new agxPowerLine.RotationalActuator(WheelHinges[3].Native.asHinge());
        left.setUseHighSpeedMode(true);
        right.setUseHighSpeedMode(true);
        PowerLine.add(clutch); PowerLine.add(input); PowerLine.add(gearbox);
        PowerLine.add(output); PowerLine.add(differential); PowerLine.add(left); PowerLine.add(right);
        bool connected = motorShaft.connect(clutch) && clutch.connect(input) && input.connect(gearbox) &&
            gearbox.connect(output) && output.connect(differential) && differential.connect(left) && differential.connect(right);
        if (!connected)
            throw new InvalidOperationException("Truck drivetrain connection failed.");
    }

    private void Update()
    {
        if (!KeyboardInput)
            return;
#if ENABLE_INPUT_SYSTEM
        var k = Keyboard.current;
        if (k == null) { Drive = Steer = Tip = 0; Brake = false; return; }
        Drive = (k.wKey.isPressed ? 1 : 0) - (k.sKey.isPressed ? 1 : 0);
        Steer = (k.aKey.isPressed ? 1 : 0) - (k.dKey.isPressed ? 1 : 0);
        Tip = (k.upArrowKey.isPressed ? 1 : 0) - (k.downArrowKey.isPressed ? 1 : 0);
        Brake = k.spaceKey.isPressed;
        if (k.pageUpKey.wasPressedThisFrame) Gear = Mathf.Clamp(Gear + 1, 2, 9);
        if (k.pageDownKey.wasPressedThisFrame) Gear = Mathf.Clamp(Gear - 1, 2, 9);
#else
        Drive = (Input.GetKey(KeyCode.W) ? 1 : 0) - (Input.GetKey(KeyCode.S) ? 1 : 0);
        Steer = (Input.GetKey(KeyCode.A) ? 1 : 0) - (Input.GetKey(KeyCode.D) ? 1 : 0);
        Tip = (Input.GetKey(KeyCode.UpArrow) ? 1 : 0) - (Input.GetKey(KeyCode.DownArrow) ? 1 : 0);
        Brake = Input.GetKey(KeyCode.Space);
        if (Input.GetKeyDown(KeyCode.PageUp)) Gear = Mathf.Clamp(Gear + 1, 2, 9);
        if (Input.GetKeyDown(KeyCode.PageDown)) Gear = Mathf.Clamp(Gear - 1, 2, 9);
#endif
    }

    private void ApplyControls()
    {
        if (isActiveAndEnabled && BeforeApplyControls != null) BeforeApplyControls();
        float drive = Mathf.Clamp(Drive, -1, 1);
        bool braking = Brake || Mathf.Abs(drive) < 1e-4f;
        if (drive < 0) Gear = 0;
        else if (drive > 0 && Gear < 2) Gear = 2;
        gearbox.setGear(Mathf.Clamp(Gear, 0, 9));
        engineRPM = Mathf.MoveTowards(engineRPM, braking ? 0 : Mathf.Abs(drive) * MaxEngineRPM,
            1800 * simulation.TimeStep);
        motorHinge.getMotor1D().setSpeed(EngineDirection * engineRPM / 9.5492968f);
        motorHinge.getMotor1D().setForceRange(-MaxEngineTorque, MaxEngineTorque);
        clutch.setEngage(!braking);
        differential.setLock(LockDifferential);
        foreach (var wheel in WheelHinges) {
            var brake = wheel.GetController<TargetSpeedController>();
            brake.Enable = braking;
            brake.Speed = 0;
            brake.ForceRange = new RangeReal(-BrakeTorque, BrakeTorque);
        }
        MotorRPM = (float)motorHinge.getCurrentSpeed() * 9.5492968f;
        TireSpeed = WheelHinges[2].GetCurrentSpeed() * TireRadius;

        steeringAngle = Mathf.MoveTowards(steeringAngle, Mathf.Clamp(Steer, -1, 1) * MaxSteeringDegrees * Mathf.Deg2Rad,
            SteeringRate * simulation.TimeStep);
        float leftAngle = 0, rightAngle = 0;
        if (Mathf.Abs(steeringAngle) > 1e-5f) {
            float radius = WheelBase / Mathf.Tan(Mathf.Abs(steeringAngle));
            float inner = Mathf.Atan2(WheelBase, radius - FrontTrack * 0.5f);
            float outer = Mathf.Atan2(WheelBase, radius + FrontTrack * 0.5f);
            leftAngle = steeringAngle > 0 ? inner : -outer;
            rightAngle = steeringAngle > 0 ? outer : -inner;
        }
        // Imported steering pins point up; AGX's handed rotation convention is negative for left.
        SteeringHinges[0].GetController<LockController>().Position = -leftAngle;
        SteeringHinges[1].GetController<LockController>().Position = -rightAngle;
        float tip = Mathf.Clamp(Tip, -1, 1);
        var bedRange = BedHinge.GetController<RangeController>().Range;
        float bedAngle = BedHinge.GetCurrentAngle();
        if ((tip > 0 && bedAngle > bedRange.Max - 0.003f) || (tip < 0 && bedAngle < bedRange.Min + 0.003f))
            tip = 0;
        foreach (var cylinder in TipCylinders)
            SetActuator(cylinder, -tip * TipSpeed);
        bool dumping = bedAngle > DumpThreshold;
        if (CargoTerrain != null && CargoTerrain.Native != null) {
            CargoTerrain.Native.setNoMerge(dumping);
            DumpFailureVolume.enabled = dumping;
        }
        IsDumping = dumping;
    }

    private static void SetActuator(Constraint c, float speed)
    {
        var motor = c.GetController<TargetSpeedController>();
        var hold = c.GetController<LockController>();
        var range = c.GetController<RangeController>();
        float p = c.GetCurrentAngle();
        if (range.Enable && ((speed < 0 && p <= range.Range.Min + 0.001f) || (speed > 0 && p >= range.Range.Max - 0.001f))) speed = 0;
        bool moving = Mathf.Abs(speed) > 1e-4f;
        if (!moving && !hold.Enable) hold.Position = p;
        hold.Enable = !moving;
        motor.Enable = moving;
        motor.Speed = speed;
    }

    private void Subscribe()
    {
        if (!subscribed && simulation != null) { simulation.StepCallbacks.PreStepForward += ApplyControls; subscribed = true; }
    }
    private void Unsubscribe()
    {
        if (subscribed && simulation != null) simulation.StepCallbacks.PreStepForward -= ApplyControls;
        subscribed = false;
    }
    protected override void OnEnable() { if (State == States.INITIALIZED) Subscribe(); }
    protected override void OnDisable()
    {
        Drive = Steer = Tip = 0; Brake = true;
        if (State == States.INITIALIZED && motorHinge != null && simulation != null) ApplyControls();
        Unsubscribe();
    }
    protected override void OnDestroy()
    {
        Unsubscribe();
        if (Simulation.HasInstance) {
            if (motorHinge != null) Simulation.Instance.Native.remove(motorHinge);
            if (PowerLine != null) Simulation.Instance.Native.remove(PowerLine);
        }
        motorHinge = null; PowerLine = null; clutch = null; gearbox = null; differential = null;
        base.OnDestroy();
    }
}
