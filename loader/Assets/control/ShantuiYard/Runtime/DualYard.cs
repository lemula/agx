using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEngine;

namespace ShantuiYard
{
    // Additional station references only in ShantuiDual. The original driver
    // retains its S02 terrain, shovel, H03 scale and cameras.
    public sealed class DualYard : MonoBehaviour
    {
        public HopperScale RockHopper;
        public Camera RockOverhead;
        public Renderer RockDestination;
        public TerrainMaterialPatch RockPatch;
#if UNITY_EDITOR
        // Assigned only on a transient, paired pilot scene. The receiver contract
        // and station appearances stay fixed when physical presets are crossed.
        [HideInInspector] public TerrainMaterialPatch PilotPatch;
#endif

        void Start()
        {
            // Probe the AGX voxels themselves, independently of the Unity terrain paint.
            var terrain = GetComponent<YardDriver>().Terrain;
            RockPatch.GetInitialized<TerrainMaterialPatch>();
            float Friction(float x)
            {
                var p = new Vector3(x, 1, 6.68f).ToHandedVec3();
                var material = terrain.Native.getTerrainMaterial(p);
                return (float)material.getBulkProperties().getFrictionAngle() * Mathf.Rad2Deg;
            }
            float rock = Friction(-12.3f), sand = Friction(0);
            float expected = terrain.DefaultTerrainMaterial.FrictionAngle;
#if UNITY_EDITOR
            if (Application.isBatchMode && PilotPatch)
                expected = PilotPatch.GetInitialized<TerrainMaterialPatch>().TerrainMaterial.FrictionAngle;
#endif
            Debug.Log($"[DualYard] AGX bulk friction angles S01={rock:F2} deg S02={sand:F2} deg");
            if (Mathf.Abs(rock - RockPatch.TerrainMaterial.FrictionAngle) > .01f ||
                Mathf.Abs(sand - expected) > .01f ||
                Mathf.Abs(rock - sand) < .01f)
                Debug.LogError("[DualYard] Unexpected AGX material assignment. Check the S01 gravel patch.");
        }
    }
}
