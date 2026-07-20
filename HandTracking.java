import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfRect;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.Videoio;
import org.opencv.highgui.HighGui;
 
import java.net.Socket;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
 
public class HandTracking {
 
    static {
        System.load("C:\\opencv\\build\\java\\x64\\opencv_java4120.dll");
        System.setProperty("java.awt.headless", "false");
    }
 
    static final byte CMD_FORWARD  = 'F';
    static final byte CMD_BACKWARD = 'B';
    static final byte CMD_LEFT     = 'L';
    static final byte CMD_RIGHT    = 'R';
    static final byte CMD_STOP     = 'S';
 
    // --- Green straw HSV tuning ---
    // Hue 40-80 = yellow-green to pure green
    // Raise Saturation min to 80 to reject dull/pale backgrounds
    // Raise Value min to 50 so dim lighting still works
    static final Scalar GREEN_LOW  = new Scalar(40,  80,  50);
    static final Scalar GREEN_HIGH = new Scalar(80, 255, 255);
 
    // Minimum contour area — smaller than a hand, big enough to ignore noise
    static final double MIN_AREA = 500;
 
    static byte lastCmd = 0;
    static Socket bridge;
    static OutputStream bridgeOut;
    static InputStream  bridgeIn;
    static boolean autonomous = false;
    static boolean evading    = false;
 
    static void sendCommand(byte cmd) {
        if (evading || autonomous) return;
        if (cmd == lastCmd) return;
        lastCmd = cmd;
        try {
            if (bridgeOut != null) {
                bridgeOut.write(cmd);
                bridgeOut.flush();
            }
        } catch (Exception e) {
            System.out.println("Send error: " + e.getMessage());
        }
    }
 
    static void checkBridgeMessages() {
        try {
            if (bridgeIn != null && bridgeIn.available() > 0) {
                int msg = bridgeIn.read();
                if (msg == 'A') {
                    autonomous = true;
                    evading    = false;
                    System.out.println("AUTONOMOUS MODE - camera paused");
                } else if (msg == 'M') {
                    autonomous = false;
                    evading    = false;
                    lastCmd    = 0;
                    System.out.println("MANUAL MODE - camera resumed / evasion cleared");
                } else if (msg == 'O') {
                    evading = true;
                    lastCmd = 0;
                    System.out.println("OBSTACLE EVASION - controls locked");
                    try {
                        if (bridgeOut != null) {
                            bridgeOut.write('O');
                            bridgeOut.flush();
                        }
                    } catch (Exception ex) {
                        System.out.println("Ack send error: " + ex.getMessage());
                    }
                }
            }
        } catch (Exception e) {
            System.out.println("Bridge read error: " + e.getMessage());
        }
    }
 
    static byte directionToCommand(String vert, String horiz) {
        if (horiz.equals("LEFT"))   return CMD_LEFT;
        if (horiz.equals("RIGHT"))  return CMD_RIGHT;
        if (vert.equals("TOP"))     return CMD_FORWARD;
        if (vert.equals("BOTTOM"))  return CMD_BACKWARD;
        return CMD_STOP;
    }
 
    public static void main(String[] args) {
 
        try {
            bridge    = new Socket("localhost", 5000);
            bridgeOut = bridge.getOutputStream();
            bridgeIn  = bridge.getInputStream();
            System.out.println("Connected to Python BLE bridge!");
            Thread.sleep(2000);
        } catch (Exception e) {
            System.out.println("WARNING: Could not connect to bridge - " + e.getMessage());
            System.out.println("Make sure bridge.py is running first!");
        }
 
        VideoCapture camera = new VideoCapture(0, Videoio.CAP_DSHOW);
        if (!camera.isOpened()) {
            System.out.println("Camera not detected!");
            return;
        }
 
        Mat frame     = new Mat();
        Mat hsv       = new Mat();
        Mat greenMask = new Mat();
        // Ellipse kernel: good for a thin elongated straw shape
        Mat kernel    = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(7, 7));
 
        while (true) {
 
            checkBridgeMessages();
 
            // --- Autonomous mode screen ---
            if (autonomous) {
                Mat waitFrame = new Mat(480, 640, 16, new Scalar(0, 0, 0));
                Imgproc.putText(waitFrame, "BOT IS AUTONOMOUS", new Point(120, 180),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 1.2, new Scalar(0, 165, 255), 2);
                Imgproc.putText(waitFrame, "Avoiding obstacles...", new Point(150, 240),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(200, 200, 200), 1);
                Imgproc.putText(waitFrame, "Returning to owner...", new Point(150, 290),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(200, 200, 200), 1);
                Imgproc.putText(waitFrame, "Camera will resume when in range", new Point(80, 360),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, new Scalar(100, 100, 100), 1);
                HighGui.imshow("Sumo Bot Control", waitFrame);
                if (HighGui.waitKey(100) == 27) break;
                continue;
            }
 
            if (!camera.read(frame) || frame.empty()) continue;
            Core.flip(frame, frame, 1);
 
            // --- Green straw detection ---
            Imgproc.cvtColor(frame, hsv, Imgproc.COLOR_BGR2HSV);
            Core.inRange(hsv, GREEN_LOW, GREEN_HIGH, greenMask);
 
            // Open removes small noise specks; close fills gaps inside the straw
            Imgproc.morphologyEx(greenMask, greenMask, Imgproc.MORPH_OPEN,  kernel);
            Imgproc.morphologyEx(greenMask, greenMask, Imgproc.MORPH_CLOSE, kernel);
            Imgproc.GaussianBlur(greenMask, greenMask, new Size(5, 5), 0);
 
            List<MatOfPoint> contours = new ArrayList<>();
            Imgproc.findContours(greenMask, contours, new Mat(),
                    Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
 
            double maxArea = 0;
            MatOfPoint bestContour = null;
            for (MatOfPoint c : contours) {
                double area = Imgproc.contourArea(c);
                if (area > maxArea) { maxArea = area; bestContour = c; }
            }
 
            if (bestContour != null && maxArea > MIN_AREA) {
 
                Rect strawRect = Imgproc.boundingRect(bestContour);
                Imgproc.rectangle(frame, strawRect, new Scalar(0, 255, 0), 2);
 
                int cx = strawRect.x + strawRect.width  / 2;
                int cy = strawRect.y + strawRect.height / 2;
                Imgproc.circle(frame, new Point(cx, cy), 6, new Scalar(0, 0, 255), -1);
 
                // Draw the contour outline around the straw
                List<MatOfPoint> contourList = new ArrayList<>();
                contourList.add(bestContour);
                Imgproc.drawContours(frame, contourList, -1, new Scalar(255, 165, 0), 2);
 
                int W = frame.width(), H = frame.height();
                String horiz = cx < W / 3 ? "LEFT" : cx > 2 * W / 3 ? "RIGHT" : "CENTER";
                String vert  = cy < H / 3 ? "TOP"  : cy > 2 * H / 3 ? "BOTTOM" : "MIDDLE";
 
                if (!evading) {
                    sendCommand(directionToCommand(vert, horiz));
                }
 
                // --- Obstacle evasion overlay ---
                if (evading) {
                    Mat overlay = frame.clone();
                    Imgproc.rectangle(overlay, new Point(0, 0), new Point(W, H),
                            new Scalar(0, 0, 180), -1);
                    Core.addWeighted(overlay, 0.35, frame, 0.65, 0, frame);
                    Imgproc.putText(frame, "!! OBSTACLE DETECTED !!", new Point(80, 80),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, new Scalar(0, 0, 255), 3);
                    Imgproc.putText(frame, "Controls LOCKED", new Point(170, 130),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(255, 255, 255), 2);
                    Imgproc.putText(frame, "Bot spinning to clear path...", new Point(110, 175),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, new Scalar(200, 200, 200), 1);
                } else {
                    Imgproc.putText(frame, "MANUAL MODE", new Point(20, 30),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.7, new Scalar(0, 255, 0), 2);
                    Imgproc.putText(frame, "Area: " + (int) maxArea, new Point(20, 90),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, new Scalar(200, 200, 200), 1);
                    Imgproc.putText(frame, "Straw detected!", new Point(20, 60),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, new Scalar(0, 255, 128), 1);
                    drawGuide(frame, W, H);
                }
 
            } else {
                if (!evading) {
                    sendCommand(CMD_STOP);
                    Imgproc.putText(frame, "No green straw - STOP", new Point(20, 55),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, new Scalar(0, 0, 255), 2);
                } else {
                    int W = frame.width(), H = frame.height();
                    Mat overlay = frame.clone();
                    Imgproc.rectangle(overlay, new Point(0, 0), new Point(W, H),
                            new Scalar(0, 0, 180), -1);
                    Core.addWeighted(overlay, 0.35, frame, 0.65, 0, frame);
                    Imgproc.putText(frame, "!! OBSTACLE DETECTED !!", new Point(80, 80),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, new Scalar(0, 0, 255), 3);
                    Imgproc.putText(frame, "Controls LOCKED - clearing path...", new Point(90, 140),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, new Scalar(255, 255, 255), 2);
                }
            }
 
            HighGui.imshow("Sumo Bot Control", frame);
            if (HighGui.waitKey(1) == 27) break;
        }
 
        sendCommand(CMD_STOP);
        try { if (bridge != null) bridge.close(); } catch (Exception e) {}
        camera.release();
        HighGui.destroyAllWindows();
    }
 
    static void drawGuide(Mat frame, int W, int H) {
        int x1 = W / 3, x2 = 2 * W / 3;
        int y1 = H / 3, y2 = 2 * H / 3;
 
        Scalar gridColor = new Scalar(80, 80, 80);
        Imgproc.line(frame, new Point(x1, 0), new Point(x1, H), gridColor, 1);
        Imgproc.line(frame, new Point(x2, 0), new Point(x2, H), gridColor, 1);
        Imgproc.line(frame, new Point(0, y1), new Point(W, y1), gridColor, 1);
        Imgproc.line(frame, new Point(0, y2), new Point(W, y2), gridColor, 1);
 
        Imgproc.putText(frame, "FWD",  new Point(x1+10, y1-10), Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(0,255,0),    1);
        Imgproc.putText(frame, "BWD",  new Point(x1+10, y2+20), Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(0,0,255),    1);
        Imgproc.putText(frame, "LEFT", new Point(5,     H/2),   Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(255,255,0),  1);
        Imgproc.putText(frame, "RIGHT",new Point(x2+5,  H/2),   Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(0,165,255),  1);
        Imgproc.putText(frame, "STOP", new Point(x1+10, H/2+5), Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(255,255,255),1);
    }
}
 