import mediapipe as mp # access data through computer vision
import cv2  #access webcam
import time # count FPS

cap = cv2.VideoCapture(0)  #variable to capture data through camera
mpHands = mp.solutions.hands # gets the data in class of recognizing hands
hands = mpHands.Hands() #instance to fetching Hands
mpDraw = mp.solutions.drawing_utils # trace landmarks on hand

pTime = 0
cTime =0


while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # convert Default image to RGB pattern.
    results = hands.process(imgRGB) #process the frame and provide result.

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks: #run for each hand.
            for id, lm in enumerate(handLms.landmark):
                # print(id, lm) # (print co-ordinates of hands position )
                h , w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h) #(convert it into pixel)
                print(id, cx, cy) #coedicates of x and y from center of landmarks from 0-20

                if id == 0 :
                    cv2.circle(img, (cx,cy) , 25, (255,0,255),cv2.FILLED)
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS) # detect points and connect the points

    # fps into text.
    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime

    # fps onto screen.
    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,0), 3)
    cv2.imshow("Image", img)
    cv2.waitKey(1)
