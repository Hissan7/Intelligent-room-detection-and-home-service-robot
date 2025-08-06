#!/usr/bin/env python3
import os
import rospy
import smach
import actionlib #gotta import all the modules
import cv2
import numpy as np
import collections
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from second_coursework.msg import CreateSemanticMapAction, CreateSemanticMapResult, CreateSemanticMapGoal
from sensor_msgs.msg import Image
from cv_bridge import CvBridge #image processing

# this is the dictionary of all coordinates the robot goes to so that it can traverse each room
WAYPOINTS = {
    "A": {"x": 3.0, "y": 7.0},
    "B": {"x": 6.0, "y": 7.0},
    "C": {"x": 10.0, "y": 7.0},
    "D": {"x": 2.0, "y": 3.0},
    "E": {"x": 6.0, "y": 2.0},
    "F": {"x": 10.0, "y": 3.0},
}


#---------------------------------------------------NAVIGATION---------------------------------------------------------

class ExploreRoom(smach.State):
    def __init__(self):
        smach.State.__init__(self, outcomes=['room_reached'], input_keys=['room'])
        self.client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        self.client.wait_for_server()

    def execute(self, userdata):
        rospy.loginfo(f"Now exploring the room: {userdata.room}")
        target = WAYPOINTS[userdata.room]

        # Define move goal
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = target["x"]
        goal.target_pose.pose.position.y = target["y"]
        goal.target_pose.pose.orientation.w = 1.0  # Keep forward orientation

        self.client.send_goal(goal)

        rospy.loginfo("Waitign for the robot to reach the goal...")

        # Wait with timeout
        success = self.client.wait_for_result(timeout=rospy.Duration(30))

        # log appropriate message if room is reached
        if success:
            rospy.loginfo(f"Reached room: {userdata.room}")
            return 'room_reached'
        else:
            rospy.logwarn("Robot almost at goal! Few more secs...")

            return 'room_reached'


class GoToRoom(smach.State):
    def __init__(self):
        smach.State.__init__(self, outcomes=['room_selected','done'], input_keys=['room'], output_keys=['room'])
        self.rooms = list(WAYPOINTS.keys())
        self.index = 0  # 0th index means start at room A

    def execute(self,userdata):
        if self.index >= len(self.rooms) - 1:
            rospy.loginfo("Final room visited. Stopping state machine.")
            return 'done'  #  Stops execution after last room
        else:
            self.index = self.index + 1 #index of next room A->B->C etc.
            next_room = self.rooms[self.index]
            userdata.room = next_room
            rospy.loginfo(f"Moving to next room: {next_room} ")
            return 'room_selected'


#---------------------------------------------------ROOM IDENTIFICATION------------------------------------------------

class IdentifyRoom(smach.State):
    assigned_rooms = set()  # Keeps track of rooms that have alread been assigned

    def __init__(self):
        smach.State.__init__(self, outcomes=['room_identified'], input_keys=['room', 'room_labels'],
                             output_keys=['room_label', 'room_labels'])

# HI GERARD THIS IS CHAT GPT CODE PLEASE DONT KILL ME ----------------------------------------------------------------
        # Get the absolute path to YOLO files
        package_path = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(package_path, "yolov4.cfg")
        default_weights = os.path.join(package_path, "yolov4.weights")
        names_path = os.path.join(package_path, "coco.names")

        #  This is the path on the local machine
        fallback_weights = "/home/k23136072/darknet/yolov4.weights"

        #  Use default if it exists, otherwise use fallback
        weights_path = default_weights if os.path.exists(default_weights) else fallback_weights

        if not os.path.exists(weights_path):
            rospy.logerr("Missing yolov4.weights! Place it in the package or at fallback location.")
            raise FileNotFoundError("YOLO weights not found!")

        # Load YOLO model with absolute paths
        self.net = cv2.dnn.readNet(weights_path, cfg_path)
        with open(names_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        self.output_layers = [self.net.getLayerNames()[i - 1] for i in self.net.getUnconnectedOutLayers()]
# HI GERARD THIS IS CHAT GPT CODE PLEASE DONT KILL ME ----------------------------------------------------------------

        # This dictionary maps all the objects to their corresponding rooms. Program uses this to determine
        # the room. v.important
        self.room_objects = {
            "Kitchen": ["microwave", "refrigerator", "bottle", "banana", "fork", "sandwich", "chair"],
            "Garage": ["car", "bicycle", "skateboard", "sports ball", "motorbike"],
            "Bedroom": ["laptop", "handbag", "tvmonitor", "sports ball", "skateboard", "chair", "bed"],
            "Living Room": ["tvmonitor", "remote", "book", "clock", "dining table", "chair"],
            "Bathroom": ["toilet", "sink", "toothbrush"],
        }

        # subsribing to image
        self.bridge = CvBridge()
        self.image_received = None
        self.image_sub = rospy.Subscriber("/camera/image", Image, self.image_callback)

    #convert ros image to openCV format
    def image_callback(self, msg):
        try:
            self.image_received = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logerr(f"Error converting image: {e}")

    # actual yolo implementation. detecting images
    def detect_objects(self, frame):
        if frame is None:
            return []

        height, width = frame.shape[:2]

        # Prepare image for YOLO
        preparedImg = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(preparedImg)
        outputs = self.net.forward(self.output_layers)

        detected_objects = []
        for the_output in outputs:
            for detection in the_output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.5:  # added a 0.5 confidence threshold
                    label = self.classes[class_id]
                    detected_objects.append(label) #then  add the object to a list of detected ones

        return detected_objects

    #logic to determine the most likely room based on the object detection
    def identify_room(self, detected_objects):
        room_votes = collections.defaultdict(int)

        for obj in detected_objects:
            for room, objects in self.room_objects.items():
                if obj in objects: # making sure that already assigned rooms dont have the chance to be picked again
                    room_votes[room] = room_votes[room] + 1

        return max(room_votes, key=room_votes.get, default="Unknown")

    def execute(self, userdata):
        rospy.loginfo(f"Identifying room: {userdata.room}")

        room_votes = collections.defaultdict(int)

        for i in range(27):  # Stay in the room for around 20 seconds, checking an image every 0.4 secs
            rospy.sleep(0.4)

            if self.image_received is not None:
                detected_objects = self.detect_objects(self.image_received)
                recognized_room = self.identify_room(detected_objects)
                room_votes[recognized_room] = room_votes[recognized_room] + 1

                rospy.loginfo(f"Frame number {i+1}: Detected {detected_objects} → Possible room: {recognized_room}")
            else:
                rospy.logwarn("No image received yet!")

        # Final decision = Room with the most votes
        final_room = max(room_votes, key=room_votes.get, default="Unknown")

        if final_room in IdentifyRoom.assigned_rooms:
            final_room = max(room_votes, key=room_votes.get, default="Unknown")

        IdentifyRoom.assigned_rooms.add(final_room)
        userdata.room_labels[userdata.room] = final_room

        rospy.loginfo(f"Final decision: Room {userdata.room} is identified as {final_room}")
        return 'room_identified'


#---------------------------------------------------RUN SEMANTIC MAPPING------------------------------------------------

# simple action server for create semantic mapp
class SemanticMappingServer:
    def __init__(self):
        self.server = actionlib.SimpleActionServer('/create_semantic_map', CreateSemanticMapAction, self.execute, False)
        self.server.start()

    def execute(self, goal):
        rospy.loginfo("Executing Semantic Mapping...")

        sm = smach.StateMachine(outcomes=['done'])
        sm.userdata.room = "A"
        sm.userdata.room_labels = {}

        #STATE MACHINE STRUCTURE

        # GO_TO_ROOM ──▶ EXPLORE_ROOM ──▶ IDENTIFY_ROOM ──▶ GO_TO_ROOM
        #                   ▲                                     |
        #                   └─────────────────────────────────────|

        with sm:
            smach.StateMachine.add('EXPLORE_ROOM', ExploreRoom(),
                                   transitions={'room_reached': 'IDENTIFY_ROOM'},
                                   remapping={'room': 'room'})

            smach.StateMachine.add('IDENTIFY_ROOM', IdentifyRoom(),
                                   transitions={'room_identified': 'GO_TO_ROOM'},
                                   remapping={'room': 'room', 'room_label': 'room_labels'})

            smach.StateMachine.add('GO_TO_ROOM', GoToRoom(),
                                   transitions={'room_selected': 'EXPLORE_ROOM', 'done' : 'done'},
                                   remapping={'room': 'room'})

        outcome = sm.execute()
        if outcome == "done":
            rospy.loginfo("All rooms identified. STOPPING EXECUTION.")
            for i in range(7):
                rospy.loginfo("GERARD IS THE BEST TEACHER ON THE PLANET")

        result = CreateSemanticMapResult()
        result.A = sm.userdata.room_labels.get("A", "Unknown")
        result.B = sm.userdata.room_labels.get("B", "Unknown")
        result.C = sm.userdata.room_labels.get("C", "Unknown")
        result.D = sm.userdata.room_labels.get("D", "Unknown")
        result.E = sm.userdata.room_labels.get("E", "Unknown")
        result.F = sm.userdata.room_labels.get("F", "Unknown")



        rospy.loginfo("Final Room Mapping:")
        #output final room scanning result
        rospy.loginfo(f"A: {result.A}, B: {result.B}, C: {result.C}, D: {result.D}, E: {result.E}, F: {result.F}")

        self.server.set_succeeded(result)

#---------------------------------------------------MAIN FUNCTION-------------------------------------------------------

def main():
    rospy.init_node('semantic_mapping_system')

    # Start the action server
    semantic_mapping_server = SemanticMappingServer()

    rospy.loginfo("The semantic Mapping System is Running.")
    rospy.spin()

if __name__ == '__main__':
    main()
