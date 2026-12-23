using agxDriveTrain;
using agxHydraulics;
using AGXUnity;
using AGXUnity.Model;
using System.Linq;
using UnityEngine;
using UnityEngine.InputSystem;

public class BedTruckController : MonoBehaviour
{
  BedTruckSteering m_steering;
  BedTruckDrivetrain m_drivetrain;
  Constraint[] m_tipHinges;

  public InputActionAsset inputAsset;
  public DeformableTerrainFailureVolume DumpFailureVolume;
  public float BrakeFriction = 1f;

  InputActionMap m_inputMap;

  // Start is called before the first frame update
  void Start()
  {
    m_steering = GetComponent<BedTruckSteering>();
    m_drivetrain = GetComponent<BedTruckDrivetrain>();
    m_tipHinges = GetComponentsInChildren<Constraint>().Where( c => c.name.Contains( "BedHinge" ) ).ToArray();
    m_inputMap = inputAsset.FindActionMap( "BedTruck" );
    m_inputMap.Enable();
  }

  // Update is called once per frame
  void Update()
  {
    float drive = m_inputMap["Drive"].ReadValue<float>();

    m_drivetrain.LeftFrontHinge.GetController<FrictionController>().FrictionCoefficient = 0.01f;
    m_drivetrain.RightFrontHinge.GetController<FrictionController>().FrictionCoefficient = 0.01f;

    if ( drive > 0 ) {
      if ( m_drivetrain.Gear < BedTruckDrivetrain.GearSelection.First )
        m_drivetrain.Gear = BedTruckDrivetrain.GearSelection.First;

      m_drivetrain.TargetSpeed = 3000;
      m_drivetrain.Clutch = true;
      if ( m_drivetrain.TireSpeed < 0 ) {
        m_drivetrain.LeftFrontHinge.GetController<FrictionController>().FrictionCoefficient = BrakeFriction;
        m_drivetrain.RightFrontHinge.GetController<FrictionController>().FrictionCoefficient = BrakeFriction;
      }
    }
    else if ( drive < 0 ) {
      m_drivetrain.Gear = BedTruckDrivetrain.GearSelection.Reverse;
      m_drivetrain.TargetSpeed = 3000;
      m_drivetrain.Clutch = true;
      if ( m_drivetrain.TireSpeed > 0 ) {
        m_drivetrain.LeftFrontHinge.GetController<FrictionController>().FrictionCoefficient = BrakeFriction;
        m_drivetrain.RightFrontHinge.GetController<FrictionController>().FrictionCoefficient = BrakeFriction;
      }
    }
    else
      m_drivetrain.TargetSpeed = 0;

    m_steering.Steering = m_inputMap[ "Steer" ].ReadValue<float>();

    if ( m_inputMap[ "Gear" ].WasPerformedThisFrame() ) {
      if ( m_inputMap[ "Gear" ].ReadValue<float>() > 0 )
        m_drivetrain.NextGear();
      else
        m_drivetrain.PreviousGear();
    }
    

    float tip = m_inputMap["Tip"].ReadValue<float>();

    bool dumping = false;
    foreach ( var h in m_tipHinges ) {
      h.GetController<TargetSpeedController>().Speed = tip * 0.5f;
      dumping |= h.GetCurrentAngle() > 0.2f;
    }

    DumpFailureVolume.enabled = dumping;
    foreach ( var terr in DumpFailureVolume.Terrains )
      if ( terr is MovableTerrain mt )
        mt.Native.setNoMerge( dumping );
  }

  private void OnGUI()
  {
    string infoText = "";
    infoText += $"Speed:\t\t{m_drivetrain.TireSpeed * -3.6:0.0} km/h\n";
    infoText += $"Gear:\t\t{m_drivetrain.Gear}\n";
    GUILayout.Label( infoText );
  }
}
