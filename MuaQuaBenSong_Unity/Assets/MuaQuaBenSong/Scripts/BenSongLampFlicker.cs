using UnityEngine;

[DisallowMultipleComponent, RequireComponent(typeof(Light))]
public sealed class BenSongLampFlicker : MonoBehaviour
{
    Light lamp;
    float nominalIntensity;
    float phase;

    void OnEnable()
    {
        lamp = GetComponent<Light>();
        nominalIntensity = lamp.intensity;
        phase = transform.position.x * 1.31f + transform.position.z * 2.17f;
    }

    void Update()
    {
        float t = Time.time;
        // Same low-frequency draw and shorter flutters as the visible wick.
        float draw = .054f * Mathf.Sin(4.7f*t + phase)
                   + .029f * Mathf.Sin(9.2f*t + 1.7f*phase)
                   + .018f * Mathf.Sin(13.9f*t + .4f*phase);
        lamp.intensity = nominalIntensity * (1f + draw);
    }

    void OnDisable()
    {
        if (lamp) lamp.intensity = nominalIntensity;
    }
}
