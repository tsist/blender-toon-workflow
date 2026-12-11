# SPDX-License-Identifier: GPL-3.0-or-later
"""Admit the current final view after Blender's native navigation modal exits."""


class NavigationRelease:
    def __init__(self):
        self.tracking = False
        self.quiet_request = None
        self.quiet_since = 0.
        self.admitted = None

    def moving(self):
        self.tracking = True
        self.quiet_request = self.admitted = None

    def ready(self, request, now, age, idle):
        if age >= idle:
            self.tracking = False
            self.quiet_request = self.admitted = None
            return True
        if self.admitted is not None:
            if request == self.admitted:
                return True
            self.tracking = False
            self.quiet_request = self.admitted = None
        if not self.tracking:
            return False
        if self.quiet_request != request:
            self.quiet_request, self.quiet_since = request, now
            return False
        if now - self.quiet_since < .008:
            return False
        self.admitted = request
        return True
