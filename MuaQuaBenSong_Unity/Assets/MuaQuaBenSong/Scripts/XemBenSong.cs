using UnityEngine;

public class XemBenSong : MonoBehaviour
{
    public Transform[] viewpoints;
    public float speed = 3.5f;
    private float yaw, pitch;

    void OnEnable() => ReadAngles();
    void ReadAngles()
    {
        yaw = transform.eulerAngles.y;
        pitch = Mathf.DeltaAngle(0, transform.eulerAngles.x);
    }

    void Update()
    {
        for (int i = 0; i < viewpoints.Length && i < 4; i++)
        {
            if (!Input.GetKeyDown((KeyCode)((int)KeyCode.Alpha1 + i))) continue;
            transform.SetPositionAndRotation(viewpoints[i].position, viewpoints[i].rotation);
            ReadAngles();
        }
        if (Input.GetMouseButton(1))
        {
            yaw += Input.GetAxisRaw("Mouse X") * 2f;
            pitch = Mathf.Clamp(pitch - Input.GetAxisRaw("Mouse Y") * 2f, -85, 85);
            transform.rotation = Quaternion.Euler(pitch, yaw, 0);
        }
        Vector3 input = new Vector3(Input.GetAxisRaw("Horizontal"),
            (Input.GetKey(KeyCode.E) ? 1 : 0) - (Input.GetKey(KeyCode.Q) ? 1 : 0), Input.GetAxisRaw("Vertical"));
        transform.Translate(Vector3.ClampMagnitude(input,1f) * speed * Time.deltaTime *
            (Input.GetKey(KeyCode.LeftShift) ? 2.5f : 1f));
    }
}
