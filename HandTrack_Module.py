import mediapipe as mp # access data through computer vision
import cv2  #access webcam
import time # count FPS

class handDetector():
    def __init__(self, mode=False, maxHands = 2, modelCom =1, detectionCon = 0.5, trackCon = 0.5 ):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.modelCom = modelCom

        self.mpHands = mp.solutions.hands # gets the data in class of recognizing hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode ,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
            model_complexity=self.modelCom) #instance to fetching Hands
        ''' Trace back error occured was due to parameter mismatched, that is present in mediapipe and one i entered.'''
        self.mpDraw = mp.solutions.drawing_utils # trace landmarks on hand


    def findHands(self, img,draw = True ):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # convert Default image to RGB pattern.
        self.results = self.hands.process(imgRGB) #process the frame and provide result.

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks: #run for each hand.
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)  # detect points and connect the points
        return img

    def findPosition(self, img, handNo=0, draw = True):

        lmlist = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                # print(id, lm) # (print co-ordinates of hands position )
                h , w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h) #(convert it into pixel)
                # print(id, cx, cy) #coedicates of x and y from center of landmarks from 0-20
                lmlist.append([id, cx, cy])
                if draw :
                    cv2.circle(img, (cx,cy) , 3, (255,0,0),cv2.FILLED)

            return  lmlist


def main():
    pTime = 0

    cap = cv2.VideoCapture(0)  # variable to capture data through camera
    detector = handDetector()
    while True:
        success, img = cap.read()
        img = detector.findHands(img)
        lmlist = detector.findPosition(img, draw = True)
        if lmlist:
            print(lmlist[16])

    # fps into text.
        cTime = time.time()
        fps = 1/(cTime - pTime)
        pTime = cTime

    # fps onto screen.
        cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN, 3, (0,0,255), 3)
        cv2.imshow("Image", img)
        cv2.waitKey(1)


if __name__ == "__main__":
    main()