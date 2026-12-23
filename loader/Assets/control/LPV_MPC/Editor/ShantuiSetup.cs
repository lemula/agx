using System;
using System.Linq;
using AGXUnity;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object=UnityEngine.Object;

namespace LoaderLpv
{
    [InitializeOnLoad]
    public static class ShantuiSetup
    {
        const string Folder="Assets/control/LPV_MPC/";
        const string Machine="Assets/import/shantui_loader/Shantui_Electric.prefab";
        const string Path=Folder+"Shantui/Shantui_Paper.unity";
        static ShantuiSetup() => EditorApplication.playModeStateChanged+=OnPlay;

        [MenuItem("Tools/LPV-MPC/4 Open Shantui electric trial")]
        public static void Open()
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(Path);
        }

        static void MakeVariant()
        {
            var src=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/import/shantui_loader/loader_shantui.prefab");
            var root=(GameObject)PrefabUtility.InstantiatePrefab(src);
            var d=root.AddComponent<ShantuiElectricDrive>();
            var groups=root.GetComponent<CollisionGroups>() ?? root.AddComponent<CollisionGroups>();
            groups.AddGroup(ShantuiElectricDrive.Group,true);
            PrefabUtility.RecordPrefabInstancePropertyModifications(groups);
            var bodies=root.GetComponentsInChildren<RigidBody>().ToDictionary(b=>b.name);
            var joints=root.GetComponentsInChildren<Constraint>().ToDictionary(c=>c.name);
            Transform Marker(string body,float z) {
                var t=new GameObject("Axle centre").transform;
                t.position=new Vector3(0,0,z);
                t.SetParent(bodies[body].transform,true);
                return t;
            }
            d.Front=Marker("前车架",ShantuiElectricDrive.Lf);
            d.Rear=Marker("后车",-ShantuiElectricDrive.Lr);
            d.Waist=joints["Hinge9"];
            var limits=d.Waist.GetController<RangeController>();
            limits.Range=new RangeReal(-.436332f,.436332f);
            limits.Enable=true;
            d.Waist.GetController<LockController>().Enable=false;
            d.Waist.GetController<TargetSpeedController>().Enable=false;
            d.Steering=new ScrewAxis(joints["转向_伸缩"],-.094f,.095f,.01f,600,250,18000);
            d.LeftLift=new ScrewAxis(joints["动臂_左_伸缩"],-.05f,.52f,.02f,360,400,18000);
            d.RightLift=new ScrewAxis(joints["动臂_右_伸缩"],-.05f,.52f,.02f,360,400,18000);
            d.Bucket=new ScrewAxis(joints["连杆_伸缩"],-.15f,.115f,.02f,660,420,23000);
            foreach(var axis in new[]{d.Steering,d.LeftLift,d.RightLift,d.Bucket}) axis.Configure();
            // CAD cylinder rods only include the exposed lower section. Add the hidden
            // stem to each moving rod so it stays inside the barrel at full lift.
            foreach(var axis in new[]{d.LeftLift,d.RightLift}) {
                var frame=axis.Joint.AttachmentPair.ReferenceFrame;
                var rod=frame.Parent;
                var stem=GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                Object.DestroyImmediate(stem.GetComponent<Collider>());
                stem.name="Inner rod";
                var dir=frame.Rotation*Vector3.forward;
                stem.transform.SetPositionAndRotation(frame.Position-.225f*dir,Quaternion.FromToRotation(Vector3.up,dir));
                stem.transform.localScale=new Vector3(.092f,.26f,.092f);
                stem.GetComponent<Renderer>().sharedMaterial=rod.GetComponentInChildren<Renderer>().sharedMaterial;
                stem.transform.SetParent(rod.transform,true);
            }
            // These seven CAD shells are non-manifold. Replace only their collision geometry.
            var rear=bodies["后车"];
            var proxies=new[]{"驾驶室_04","驾驶室_09","后车架_02","后车架_08","后车架_09","后车架_13","后车架_15"};
            foreach(var mesh in rear.GetComponentsInChildren<AGXUnity.Collide.Mesh>()) {
                if (!proxies.Contains(mesh.name.Replace("_Trimesh",""))) continue;
                var bounds=new Bounds();
                bool first=true;
                foreach(var source in mesh.SourceObjects)
                    foreach(var point in source.vertices) {
                        var v=mesh.transform.TransformPoint(point);
                        if (first) bounds=new Bounds(v,Vector3.zero);
                        else bounds.Encapsulate(v);
                        first=false;
                    }
                if(first || mesh.GetComponentInChildren<Renderer>()) throw new InvalidOperationException(mesh.name);
                var proxy=new GameObject(mesh.name+" bounds");
                proxy.transform.position=bounds.center;
                proxy.transform.SetParent(rear.transform,true);
                var box=proxy.AddComponent<AGXUnity.Collide.Box>();
                box.HalfExtents=bounds.extents;
                box.Material=mesh.Material;
                box.EnableMassProperties=false;
                // AGX collects shapes even under inactive transforms. Remove this component
                // from the variant only, leaving the original AGX import untouched.
                Object.DestroyImmediate(mesh);
            }
            d.Wheels=new[]{"Hinge3","Hinge4","Hinge6","Hinge7"}.Select(n=>joints[n]).ToArray();
            int i=0;
            foreach(var name in new[]{"左前轮","右前轮","左后轮","右后轮"}) {
                var b=bodies[name];
                foreach(var mesh in b.GetComponentsInChildren<AGXUnity.Collide.Shape>()) {
                    mesh.CollisionsEnabled=false;
                    PrefabUtility.RecordPrefabInstancePropertyModifications(mesh);
                }
                var tread=new GameObject("Rolling surface");
                tread.transform.position=b.transform.position;
                tread.transform.rotation=Quaternion.Euler(0,0,90);
                tread.transform.SetParent(b.transform,true);
                var cylinder=tread.AddComponent<AGXUnity.Collide.Cylinder>();
                cylinder.Radius=d.Radius;
                cylinder.Height=.395f;
                cylinder.EnableMassProperties=false;
                var wheel=d.Wheels[i++];
                var motor=wheel.GetController<TargetSpeedController>();
                motor.Enable=true;
                motor.LockAtZeroSpeed=true;
                motor.Speed=0;
                motor.Compliance=1e-9f;
                motor.ForceRange=new RangeReal(-d.WheelTorque,d.WheelTorque);
            }
            foreach(var c in joints.Values) PrefabUtility.RecordPrefabInstancePropertyModifications(c);
            if (!PrefabUtility.SaveAsPrefabAsset(root,Machine)) throw new InvalidOperationException("Variant not saved");
            Object.DestroyImmediate(root);
        }

        static void Build()
        {
            var scene=EditorSceneManager.OpenScene(Folder+"Official/DL300_Paper.unity");
            var original=Object.FindObjectOfType<Dl300Trial>();
            Object.DestroyImmediate(original.Loader.gameObject);
            MakeVariant();
            var root=(GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(Machine));
            root.transform.SetPositionAndRotation(new Vector3(7.88f,.593f,.5f),Quaternion.Euler(0,90,0));
            PrefabUtility.RecordPrefabInstancePropertyModifications(root.transform);
            var run=original.gameObject.AddComponent<ShantuiTrial>();
            run.name="Shantui | Electric cylinder trial";
            run.Vehicle=root.GetComponent<ShantuiElectricDrive>();
            run.Cargo=original.Cargo;
            run.Pile=original.Pile;
            run.Truck=original.Truck;
            run.Bed=original.Bed;
            run.Trace=original.Trace;
            run.Truck.position-=Vector3.forward*.95f;
            PrefabUtility.RecordPrefabInstancePropertyModifications(run.Truck);
            foreach(var line in run.GetComponentsInChildren<LineRenderer>()) {
                if(!line.name.StartsWith("Parking")) continue;
                for(int j=0;j<line.positionCount;j++) line.SetPosition(j,line.GetPosition(j)-Vector3.forward*.95f);
            }
            var segments=Newtonsoft.Json.Linq.JObject.Parse(System.IO.File.ReadAllText(Folder+"Routes/shantui.json"))["segments"];
            for(int i=0;i<4;i++) {
                var points=segments[i]["x"].Select(x=>new Vector3((float)x[0],.025f,(float)x[1])).ToArray();
                run.transform.Find("Reference "+(i+1)).GetComponent<LineRenderer>().SetPositions(points);
                if (i==0) foreach(var line in run.GetComponentsInChildren<LineRenderer>()) {
                    if(line.name!="Station" || line.GetPosition(0).x > -2) continue;
                    for(int j=0;j<line.positionCount;j++) line.SetPosition(j,line.GetPosition(j)+points[50]-new Vector3(-5.48f,.025f,-1.31f));
                }
            }
            for(int i=0;i<8;i++) {
                var rock=run.Cargo.GetChild(i);
                rock.position=new Vector3(11.05f,.644f,.54f+.245f*(i-3.5f));
                rock.GetComponent<AGXUnity.Collide.Sphere>().Radius=.11f;
                rock.GetChild(0).localScale=Vector3.one*.22f;
            }
            Object.DestroyImmediate(original);
            if(!EditorSceneManager.SaveScene(scene,Path)) throw new InvalidOperationException("Scene not saved");
        }

        public static void Run()
        {
            if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
            if (Environment.GetEnvironmentVariable("LPV_BUILD") == "1") Build();
            EditorSceneManager.OpenScene(Path);
            EditorApplication.isPlaying = true;
        }

        static void OnPlay(PlayModeStateChange state)
        {
            if (!Application.isBatchMode || state != PlayModeStateChange.EnteredPlayMode) return;
            EditorApplication.delayCall += () => {
                var run = Object.FindObjectOfType<ShantuiTrial>();
                if (!run) return;
                var sim = Simulation.Instance;
                sim.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
                EditorApplication.CallbackFunction pump = null;
                pump = () => {
                    try {
                        for (int i=0;i<100 && !run.Done;i++) sim.DoStep();
                        if (!run.Done) return;
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(run.Success ? 0 : 1);
                    }
                    catch (System.Exception ex) {
                        Debug.LogException(ex);
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(1);
                    }
                };
                EditorApplication.update += pump;
            };
        }
    }
}
