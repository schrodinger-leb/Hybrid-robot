import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.Videoio;

public class CameraTest {

    static {
        System.load("C:\\opencv\\build\\java\\x64\\opencv_java4120.dll");
    }

    public static void main(String[] args) {

        VideoCapture camera = new VideoCapture(0, Videoio.CAP_DSHOW);

        if(camera.isOpened()){
            System.out.println("Camera WORKING");
        }
        else{
            System.out.println("Camera NOT detected");
        }

        camera.release();
    }
}