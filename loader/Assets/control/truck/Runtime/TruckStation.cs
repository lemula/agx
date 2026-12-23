using UnityEngine;

namespace TruckControl
{
    public sealed class TruckStation : MonoBehaviour
    {
        public string StationId;
        public Station Read()
        {
            var p = transform.position;
            var f = transform.forward;
            return new Station { id = StationId, x = p.z, y = -p.x, yaw = System.Math.Atan2(-f.x, f.z) };
        }
        void OnDrawGizmos()
        {
            Gizmos.color = StationId != null && StationId.Contains("dump") ? Color.yellow : Color.cyan;
            Gizmos.DrawWireCube(transform.position + Vector3.up * 0.04f, new Vector3(0.12f, 0.08f, 0.12f));
            Gizmos.DrawRay(transform.position, transform.forward * 0.6f);
        }
    }
}
