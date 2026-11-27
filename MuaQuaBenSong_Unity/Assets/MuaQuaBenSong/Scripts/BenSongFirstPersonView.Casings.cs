using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class BenSongFirstPersonView
{
    [SerializeField] Mesh casingMesh;
    [SerializeField] Material casingMaterial;
    ParticleSystem casingParticles;

    void EmitCasing()
    {
        if (!presentation || !presentationForward || !playerCamera || !casingMesh || !casingMaterial) return;
        if (!casingParticles) casingParticles = CreateCasings();
        if (!casingParticles.isPlaying) casingParticles.Play(false);

        var cameraFrame = playerCamera.transform;
        var origin = Vector3.Lerp(presentation.position, presentationForward.position, .17f);
        var tumble = shotPhase;
        var particle = new ParticleSystem.EmitParams
        {
            position = origin + cameraFrame.right * .034f - cameraFrame.up * .014f,
            velocity = cameraFrame.right * (1.85f + .55f * tumble) + Vector3.up * (.67f + .40f * tumble)
                - cameraFrame.forward * (.15f + .16f * tumble),
            startLifetime = .43f,
            startSize3D = new Vector3(.0072f, .0175f, .0072f),
            rotation3D = (cameraFrame.rotation * Quaternion.Euler(25f, 30f * tumble, 70f)).eulerAngles,
            angularVelocity3D = new Vector3(330f, 95f, 400f + 250f * tumble),
            startColor = Color.white
        };
        casingParticles.Emit(particle, 1);
    }

    ParticleSystem CreateCasings()
    {
        var holder = new GameObject("EjectedBrass");
        holder.layer = gameObject.layer;
        holder.transform.SetParent(transform, false);
        var system = holder.AddComponent<ParticleSystem>();
        system.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        var main = system.main;
        main.playOnAwake = false;
        main.loop = false;
        main.duration = .6f;
        main.startLifetime = .43f;
        main.simulationSpace = ParticleSystemSimulationSpace.World;
        main.scalingMode = ParticleSystemScalingMode.Shape;
        main.gravityModifier = .70f;
        main.maxParticles = 8;
        main.startSize3D = true;
        main.startRotation3D = true;
        var emission = system.emission;
        emission.enabled = false;
        var shape = system.shape;
        shape.enabled = false;
        var renderer = system.GetComponent<ParticleSystemRenderer>();
        renderer.renderMode = ParticleSystemRenderMode.Mesh;
        renderer.alignment = ParticleSystemRenderSpace.World;
        renderer.mesh = casingMesh;
        renderer.sharedMaterial = casingMaterial;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        return system;
    }
}
