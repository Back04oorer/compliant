#!/usr/bin/env python3
"""Check the ROS 1 image used for archived data and cameras."""
import cv_bridge
import rosbag
import rospy
from sensor_msgs.msg import JointState

if __name__ == "__main__":
    print("ROS 1 camera and bag modules available")
