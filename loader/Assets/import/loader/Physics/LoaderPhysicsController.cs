using System;
using System.Linq;
using AGXUnity;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

/// <summary>AGX actuators for the imported loader's single-body wheels and hydraulic linkage.</summary>
[DisallowMultipleComponent]
public sealed class LoaderPhysicsController : ScriptComponent
{
    public Constraint[] WheelHinges = new Constraint[4];
    public float[] WheelRadii = new float[4];
    public float[] WheelDirections = new float[] { -1, -1, -1, -1 };
    public Constraint SteeringHinge;
    public Constraint[] LiftCylinders = new Constraint[2];
    public Constraint TiltCylinder;
    public ContactMaterial[] ContactMaterials = new ContactMaterial[0];

    [Header("Commands (-1 to 1); disable KeyboardInput for programmatic control")]
    public bool KeyboardInput = true;
    [Range(-1, 1)] public float Drive;
    [Range(-1, 1)] public float Steer;
    [Range(-1, 1)] public float Elevate;
    [Range(-1, 1)] public float Tilt;
    public bool Brake;

    [Header("Actuator tuning for this 1.2 tonne model")]
    [Min(0)] public float MaxDriveSpeed = 1.5f;
    [Min(0)] public float DriveAcceleration = 1.0f;
    [Min(0)] public float DriveTorque = 300f;
    [Min(0)] public float BrakeTorque = 600f;
    [Min(0)] public float SteeringSpeed = 0.3f;
    [Min(0)] public float LiftSpeed = 0.04f;
    [Min(0)] public float TiltSpeed = 0.035f;

    private bool subscribed;
    private float driveSpeed;
    private Simulation simulation;

    protected override void OnAwake()
    {
        // Awake precedes all Start calls, so materials and collision rules are
        // registered before the manager initializes. Each instance has its own tag.
        foreach (var material in ContactMaterials)
            if (material != null)
                ContactMaterialManager.Instance.Add(material);
        var tag = "LoaderInternal_" + GetInstanceID();
        var groups = GetComponent<CollisionGroups>() ?? gameObject.AddComponent<CollisionGroups>();
        groups.AddGroup(tag, true);
        CollisionGroupsManager.Instance.SetEnablePair(tag, tag, false);
    }

    protected override bool Initialize()
    {
        var actuators = WheelHinges.Concat(LiftCylinders)
            .Concat(new[] { SteeringHinge, TiltCylinder }).ToArray();
        if (WheelHinges.Length != 4 || WheelRadii.Length != 4 || WheelDirections.Length != 4 ||
            LiftCylinders.Length != 2 || actuators.Any(c => c == null) ||
            WheelRadii.Any(r => r <= 0)) {
            Debug.LogError("LoaderPhysicsController: incomplete actuator configuration.", this);
            return false;
        }
        simulation = Simulation.Instance.GetInitialized<Simulation>();
        foreach (var constraint in actuators)
            if (constraint.GetInitialized<Constraint>() == null)
                return false;
        // This also supports adding the loader to an already initialized simulation.
        foreach (var material in ContactMaterials)
            if (material != null)
                simulation.Native.getMaterialManager().add(material.GetInitialized<ContactMaterial>().Native);
        GetComponent<CollisionGroups>().GetInitialized<CollisionGroups>();
        CollisionGroupsManager.Instance.GetInitialized<CollisionGroupsManager>();
        Subscribe();
        return true;
    }

    private void Update()
    {
        if (!KeyboardInput)
            return;
#if ENABLE_INPUT_SYSTEM
        var keyboard = Keyboard.current;
        if (keyboard == null) {
            ClearCommands();
            return;
        }
        Drive = (keyboard.wKey.isPressed ? 1 : 0) - (keyboard.sKey.isPressed ? 1 : 0);
        Steer = (keyboard.aKey.isPressed ? 1 : 0) - (keyboard.dKey.isPressed ? 1 : 0);
        Elevate = (keyboard.upArrowKey.isPressed ? 1 : 0) - (keyboard.downArrowKey.isPressed ? 1 : 0);
        Tilt = (keyboard.rightArrowKey.isPressed ? 1 : 0) - (keyboard.leftArrowKey.isPressed ? 1 : 0);
        Brake = keyboard.spaceKey.isPressed;
#else
        Drive = (Input.GetKey(KeyCode.W) ? 1 : 0) - (Input.GetKey(KeyCode.S) ? 1 : 0);
        Steer = (Input.GetKey(KeyCode.A) ? 1 : 0) - (Input.GetKey(KeyCode.D) ? 1 : 0);
        Elevate = (Input.GetKey(KeyCode.UpArrow) ? 1 : 0) - (Input.GetKey(KeyCode.DownArrow) ? 1 : 0);
        Tilt = (Input.GetKey(KeyCode.RightArrow) ? 1 : 0) - (Input.GetKey(KeyCode.LeftArrow) ? 1 : 0);
        Brake = Input.GetKey(KeyCode.Space);
#endif
    }

    private void ClearCommands()
    {
        Drive = Steer = Elevate = Tilt = 0;
        Brake = false;
    }

    private void ApplyControls()
    {
        float target = Brake ? 0 : Mathf.Clamp(Drive, -1, 1) * MaxDriveSpeed;
        driveSpeed = Mathf.MoveTowards(driveSpeed, target,
            DriveAcceleration * (Brake ? 4 : 1) * simulation.TimeStep);
        for (int i = 0; i < WheelHinges.Length; ++i) {
            var motor = WheelHinges[i].GetController<TargetSpeedController>();
            float torque = Brake || Mathf.Abs(target) < 1e-4f ? BrakeTorque : DriveTorque;
            motor.ForceRange = new RangeReal(-torque, torque);
            motor.Enable = true;
            motor.Speed = WheelDirections[i] * driveSpeed / WheelRadii[i];
        }
        SetActuator(SteeringHinge, Mathf.Clamp(Steer, -1, 1) * SteeringSpeed);
        // Both rods use the same imported attachment orientation: negative extends.
        foreach (var lift in LiftCylinders)
            SetActuator(lift, -Mathf.Clamp(Elevate, -1, 1) * LiftSpeed);
        SetActuator(TiltCylinder, Mathf.Clamp(Tilt, -1, 1) * TiltSpeed);
    }

    private static void SetActuator(Constraint constraint, float speed)
    {
        var motor = constraint.GetController<TargetSpeedController>();
        var hold = constraint.GetController<LockController>();
        var limit = constraint.GetController<RangeController>();
        float position = constraint.GetCurrentAngle();
        if (limit.Enable && ((speed < 0 && position <= limit.Range.Min + 0.001f) ||
                             (speed > 0 && position >= limit.Range.Max - 0.001f)))
            speed = 0;
        bool moving = Mathf.Abs(speed) > 1e-4f;
        if (!moving && !hold.Enable)
            hold.Position = position;
        hold.Enable = !moving;
        motor.Enable = moving;
        motor.Speed = speed;
    }

    private void Subscribe()
    {
        if (subscribed || simulation == null)
            return;
        simulation.StepCallbacks.PreStepForward += ApplyControls;
        subscribed = true;
    }

    private void Unsubscribe()
    {
        if (subscribed && simulation != null)
            simulation.StepCallbacks.PreStepForward -= ApplyControls;
        subscribed = false;
    }

    protected override void OnEnable()
    {
        if (State == States.INITIALIZED)
            Subscribe();
    }

    protected override void OnDisable()
    {
        ClearCommands();
        driveSpeed = 0;
        if (State == States.INITIALIZED && simulation != null) {
            ApplyControls();
            Unsubscribe();
        }
    }

    protected override void OnDestroy()
    {
        Unsubscribe();
        base.OnDestroy();
    }
}
