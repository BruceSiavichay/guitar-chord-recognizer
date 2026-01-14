import cv2
import time
import os
import HandTrackingModule as htm
import math
import numpy as np

wCam, hCam = 1280, 720

#cap = cv2.VideoCapture('TestVideos/testvideo1.mp4')
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

folderPath = "ChordImages"
imageList = os.listdir(folderPath)
overlayList = []

chordArrays = {
    "A" : np.array([0.86, 0.4, 0.48, 0.78, 0.9, 0.88, 0.48, 0.7, 0.8, 2.42, 1.96, 1.62, 1.82, 1.99]),
    "A7" : np.array([1.0, 1.0, 0.3, 0.46, 0.98, 0.94, 0.96, 0.98, 0.98, 2.55, 2.2, 2.83, 2.55, 2.94]),
    "Am" : np.array([0.89, 0.56, 0.32, 0.39, 0.84, 0.98, 0.88, 0.87, 0.86, 2.3, 2.13, 2.74, 2.32, 2.5]),
    "C" : np.array([0.66, 0.59, 0.38, 0.46, 0.96, 0.91, 0.86, 0.68, 0.61, 2.47, 1.39, 2.76, 2.27, 2.12]),
    "C7" : np.array([0.59, 0.68, 0.4, 0.2, 0.96, 0.82, 0.84, 0.9, 0.9, 2.12, 0.79, 1.97, 1.84, 1.7]),
    "D" : np.array([0.5, 0.18, 0.3, 0.26, 0.96, 0.92, 0.9, 0.94, 0.98, 2.31, 3.56, 4.26, 3.3, 3.01]),
    "D7" : np.array([0.76, 0.5, 0.31, 0.32, 0.98, 0.92, 1.0, 0.96, 0.96, 2.42, 0.73, 5.84, 8.69, 7.21]),
    "Dm" : np.array([0.48, 0.74, 0.48, 0.7, 0.8, 0.88, 0.86, 0.9, 0.94, 2.0, 1.6, 2.54, 2.92, 2.42]),
    "E" : np.array([0.76, 0.62, 0.3, 0.88, 0.84, 0.96, 0.96, 0.91, 0.82, 2.08, 2.16, 2.52, 2.4, 1.87]),
    "E7" : np.array([0.62, 0.44, 0.36, 0.36, 0.96, 0.9, 0.88, 0.88, 0.94, 2.62, 2.2, 2.58, 2.85, 3.66]),
    "Em" : np.array([0.62, 1.0, 0.24, 0.43, 0.98, 0.86, 0.9, 0.94, 0.86, 2.44, 2.0, 2.12, 2.08, 1.98]),
    "G" : np.array([1.0, 1.0, 1.0, 1.0, 0.98, 0.84, 0.90, 0.94, 0.88, 2.66, 1.98, 2.02, 2.16, 1.65])
}

for imgPath in imageList:
    image = cv2.imread(f'{folderPath}/{imgPath}')
    overlayList.append(image)

image = cv2.imread('ChordList/chords_list.png')
overlayList.append(image)

pTime = 0
detectedChord = ""
alpha = 0.7
skip = 150 #measured in pixels

detector = htm.handDetector(detectionCon=0.65)

mode = "Right"
prevlmList = []


def changeMode(event, x, y, flags, param):
    global mode, prevlmList
    if event == cv2.EVENT_LBUTTONDOWN:
        if (x >= 1160 and x <= 1190) and (y >= 15 and y <= 45):
            prevlmList = []
            if mode == "Right":
                mode = "Left"
            else:
                mode = "Right"

averageNums = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

while True:
    success, img = cap.read()
    if mode == "Right":
        img = detector.findHands(img, draw=False) 
    else:
        img = detector.findHands(cv2.flip(img, 1), draw=False)

    cv2.putText(img, f'Focus camera on fretting hand and ensure good lighting and contrast for best results.', (280, 700), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 2)
    if mode == "Right":
        cv2.putText(img, f'Left Hand Mode: OFF', (1090, 65), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 2)
        cv2.circle(img, (1175, 30), 15, (0, 0, 255), cv2.FILLED)
    else:
        cv2.putText(img, f'Left Hand Mode: ON', (1090, 65), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 2)
        cv2.circle(img, (1175, 30), 15, (0, 255, 0), cv2.FILLED)

    lmList = detector.findPosition(img, draw=False)

    if len(prevlmList) != 0 and len(lmList) != 0:
        currPalm = lmList[0]
        prevPalm = prevlmList[0]

        #calculates distance between prev palm position and current
        length = math.sqrt((currPalm[1]-prevPalm[1])**2 + (currPalm[2]-prevPalm[2])**2)

        #if jump is too high ignore, else use smooth it
        if length > skip:
            for i in range(len(lmList)):
                lmList[i][1] = prevlmList[i][1]
                lmList[i][2] = prevlmList[i][2]
                lmList[i][3] = prevlmList[i][3]
        else:
            for i in range(len(lmList)):
                lmList[i][1] = alpha * lmList[i][1] + (1 - alpha) * prevlmList[i][1]
                lmList[i][2] = alpha * lmList[i][2] + (1 - alpha) * prevlmList[i][2]
                lmList[i][3] = alpha * lmList[i][3] + (1 - alpha) * prevlmList[i][3]

    prevlmList = []        
    for i in range(len(lmList)):
        prevlmList.append(lmList[i].copy())

    chordDescription = np.array([])
    if len(lmList) != 0:
        palm_x1, palm_y1 = lmList[0][1], lmList[0][2]
        palm_x2, palm_y2 = lmList[9][1], lmList[9][2]
        palm_length = math.hypot(palm_x2 - palm_x1, palm_y2 - palm_y1)

        #finger distance
        for id in range(1, 5):
            x1, y1, z1 = lmList[id * 4][1], lmList[id * 4][2], lmList[id * 4][3]
            x2, y2, z2 = lmList[(id + 1) * 4][1], lmList[(id + 1) * 4][2], lmList[(id + 1) * 4][3]

            length = math.sqrt((x2-x1)**2 + (y2-y1)**2 + (z2-z1)**2)

            #normalize distance between each finger based on palm length
            norm_length = round(float(np.interp(length, [0, palm_length], [0, 1])), 2)

            chordDescription = np.append(chordDescription, norm_length)

        #angles
        for id in range(1, 6):
            angle_x1, angle_y1, angle_z1 = lmList[(id * 4) - 2][1], lmList[(id * 4) - 2][2], lmList[(id * 4) - 2][3]
            angle_x2, angle_y2, angle_z2 = lmList[(id * 4) - 1][1], lmList[(id * 4) - 1][2], lmList[(id * 4) - 2][3]
            angle_x3, angle_y3, angle_z3 = lmList[(id * 4) - 0][1], lmList[(id * 4) - 0][2], lmList[(id * 4) - 2][3]

            #this is to calculate the angle, must be numpy array
            a = np.array([angle_x1, angle_y1, angle_z1])
            b = np.array([angle_x2, angle_y2, angle_z2])
            c = np.array([angle_x3, angle_y3, angle_z3])

            cos_angle = np.dot(a - b, c - b)/(np.linalg.norm(a-b) * np.linalg.norm(c-b))
            angle = np.arccos(cos_angle)

            #print(f'{id} : {np.degrees(angle)}')

            #normalizes angle of finger from 0-1, turns it to a float, rounds it to 2nd decimal, and appends to list
            chordDescription = np.append(chordDescription, round(float(np.interp(np.degrees(angle), [0, 180], [0, 1])), 2))


        #curl ratio
        for id in range(1, 6):
            TIP_x, TIP_y, TIP_z = lmList[id * 4][1], lmList[id * 4][2], lmList[id * 4][3]
            MCP_x, MCP_y, MCP_z = lmList[(id * 4) - 3][1], lmList[(id * 4) - 3][2], lmList[(id * 4) - 3][3]
            PIP_x, PIP_y, PIP_z = lmList[(id * 4) - 2][1], lmList[(id * 4) - 2][2], lmList[(id * 4) - 2][3]

            TIP_MCP_length = math.sqrt((TIP_x-MCP_x)**2 + (TIP_y-MCP_y)**2 + (TIP_z-MCP_z)**2)
            PIP_MCP_length = math.sqrt((PIP_x-MCP_x)**2 + (PIP_y-MCP_y)**2 + (PIP_z-MCP_z)**2)

            if PIP_MCP_length != 0:
                curl = TIP_MCP_length/PIP_MCP_length

            chordDescription = np.append(chordDescription, round(curl, 2))

        for id, num in enumerate(chordDescription):
            total = averageNums[id]
            averageNums[id] = round((total + num)/2, 2)

        #classification
        min = float("inf")
        minIndex = 0
        count = 0
        minChord = np.array([])
        for chordLetter, chord in chordArrays.items():
            #using euclidean distance to get array closest to what we have
            distance = np.linalg.norm(chordDescription - chord)
            if min > distance:
                min = distance
                detectedChord = chordLetter
                minIndex = count
                minChord = chord
            count += 1

        confidence = round((1 - (min / np.linalg.norm(minChord))) * 100, 1)
        
        #print(minIndex)
        if confidence > 70.0:
            h, w, c = overlayList[minIndex].shape
            img[hCam-h:hCam, wCam-w:wCam] = overlayList[minIndex]
            color = (255, 255, 255)
            if confidence > 85.0:
                color = (0, 255, 0)
            else:
                color = (0, 255, 255)
            cv2.putText(img, f'Accuracy: {confidence}%', (wCam-w-20, hCam-h-20), cv2.FONT_HERSHEY_PLAIN, 1, color, 1)

        
    #print(chordDescription)
    #print(detectedChord)
    #print(averageNums)

    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (40, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 2)

    h, w, c = overlayList[-1].shape
    img[hCam-h:hCam, 0:w] = overlayList[-1]

    cv2.imshow("Image", img)
    cv2.setMouseCallback("Image", changeMode)
    cv2.waitKey(1)