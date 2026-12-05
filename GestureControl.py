import math
import cv2
import time
import numpy as np
import HandTrack_Module as htm

############ PARAMETER ############

wCam, hCam = 640, 480
pTime = 0

################# Accessing volume/speaker of device ##################

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# initialization
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_, CLSCTX_ALL, None)

volume = cast(interface, POINTER(IAudioEndpointVolume))
# volume.GetMute()
# volume.GetMasterVolumeLevel()
volRange = volume.GetVolumeRange()  # (-96.0 = Minimum, 0.0 = Maxmum, 0.125)
#VolRange is created as a list


minVol = volRange[0]
maxVol = volRange[1]
vol = 0
volBar = 400 # at this point value is 0
volPer = 0
####################################

cap = cv2.VideoCapture(0)  # variable to capture data through camera
cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(detectionCon= 0.7)

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmlist = detector.findPosition(img)
    if lmlist:
        # print(lmlist[4], lmlist[8])

        x1, y1 = lmlist[4][1], lmlist[4][2]
        x2, y2 = lmlist[8][1], lmlist[8][2]
        cx, cy = (x1+x2) // 2, (y1+y2) // 2

        cv2.circle(img, (x1,y1), 15, (255,0,255), cv2.FILLED)
        cv2.circle(img, (x2,y2), 15, (255,0,255), cv2.FILLED)
        cv2.line(img,(x1,y1),(x2,y2), (255,255,255), 3)
        cv2.circle(img, (cx,cy), 8, (255,0,255), cv2.FILLED)

        length = math.hypot(x2-x1, y2-y1)
        # print(int(length))

        # Hand Range in 640x480 window  50-300
        # Vol Range is -96 to 0

################ length to vol conversion ####################
        # interpret(var_to convert, range of var {here, range of hypo}  ,within r_ange)
        vol = np.interp(length, [10,170], [minVol,maxVol])
        volBar = np.interp(length, [10, 170], [400,150])
        # volume to percentage
        volPer = np.interp(length, [10, 170], [0,100])
        volume.SetMasterVolumeLevel(vol, None)  # 0 signifies 100% vol
###############################################################
        if length<10:
            cv2.circle(img, (cx,cy), 15, (0,255,0), cv2.FILLED)
             # initial position, ending position

                    # 150 max vol pos and 400 min vol pos
    cv2.rectangle(img, (50,150), (85,400), (0,255,0),3) # structure
    cv2.rectangle(img, (50, int(volBar)),(85, 400), (0, 255, 0), cv2.FILLED) # variable

    # fps into text.
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    # fps onto screen.
    cv2.putText(img,f'FPS : {int(fps)}', (40,70), cv2.FONT_HERSHEY_PLAIN, 2, (0,0,0), 2)
    # percentage
    cv2.putText(img, f'VOL : {int(volPer)} %', (50, 450), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    cv2.imshow("Image", img)
    cv2.waitKey(1)
