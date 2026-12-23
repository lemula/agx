using agxVehicle;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.InputSystem;

public class MachineSelection : MonoBehaviour
{
  public InputActionAsset InputAsset;
  public List<MonoBehaviour> ControllerScripts = new List<MonoBehaviour>();

  private int m_selected = 0;

  InputActionMap m_inputMap;

  // Start is called before the first frame update
  void Start()
  {
    m_inputMap = InputAsset.FindActionMap( "MachineSelection" );
    m_inputMap.Enable();
  }

  // Update is called once per frame
  void Update()
  {
    if ( m_inputMap[ "Swap" ].WasPerformedThisFrame() )
      m_selected = ( m_selected + 1 ) % ControllerScripts.Count;

    for(int i = 0; i < ControllerScripts.Count; i++ ) {
      ControllerScripts[ i ].enabled = i == m_selected;
      ControllerScripts[ i ].gameObject.GetComponentsInChildren<Camera>(true).First().gameObject.SetActive(i == m_selected);
    }
  }
}
