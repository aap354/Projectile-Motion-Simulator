==> Projectile Motion Simulator

## Overview

I am so happy to share my first physics project. This project is an interactive projectile motion simulator written in Python. It was developed to explore the physics of two-dimensional motion under gravity and to compare ideal projectile motion with more realistic trajectories that include air resistance.

The simulator combines analytical solutions from classical mechanics with numerical methods and interactive visualization. Users can modify launch conditions such as initial velocity, launch angle, initial height, and drag parameters, then observe how these factors influence the projectile's trajectory.

In addition to static plots generated with Matplotlib, the project includes a real-time simulation built with Pygame that displays the projectile's motion, velocity vectors, trajectory trail, and flight statistics.

## Physics Background

Projectile motion is one of the fundamental applications of Newtonian mechanics. In the absence of air resistance, the motion can be solved analytically by separating horizontal and vertical components.

For the ideal case:

- Horizontal acceleration is zero.
- Vertical acceleration is constant and equal to gravitational acceleration( g = 9.8 m/s^2).
- The trajectory follows a parabolic path.

To model more realistic motion, the simulator also includes quadratic air resistance. The drag force is proportional to the square of the projectile's speed and acts opposite to the direction of motion. Since no closed-form analytical solution exists for this case, the equations of motion are solved numerically using Euler's Method.

## Features

- Analytical solution for ideal projectile motion
- Numerical simulation including air resistance
- User-defined launch velocity, angle, and initial height
- Adjustable drag coefficient, mass, cross-sectional area, and air density
- Real-time Pygame visualization
- Velocity vector display
- Motion trail visualization
- Flight telemetry panel
- Trajectory analysis plots
- Velocity component analysis plots
- Impact effects and particle animations

## Technologies Used

- Python
- NumPy
- Matplotlib
- Pygame

## Numerical Methods

For simulations that include air resistance, the equations of motion are integrated using Euler's Method with a small time step.

At each iteration:

1. Drag forces are calculated from the current velocity.
2. Accelerations are computed.
3. Velocities are updated.
4. Positions are updated.

This approach allows the simulator to model situations where analytical solutions are not available.

## Example Outputs

The program generates:

- Projectile trajectory plots
- Height vs. time graphs
- Velocity component analysis
- Interactive real-time simulations

Screenshots of these outputs can be found in the `figures` directory.

## What I Learned

Through this project I gained experience with:

- Object-oriented programming in Python
- Numerical integration techniques
- Physics simulation development
- Data visualization with Matplotlib
- Interactive graphical applications using Pygame
- Version control using Git and GitHub

The project also provided a practical introduction to computational physics, where numerical methods are used to investigate systems that cannot always be solved analytically.

## Future Improvements

Potential future extensions include:

- Runge-Kutta (RK4) integration
- Variable atmospheric density
- Wind modeling
- Magnus effect (spin-induced lift)
- Three-dimensional trajectories
- Monte Carlo uncertainty analysis

## Author

~ Aditya Patel

Physics and computational science enthusiast interested in astrophysics, scientific computing, and simulation-based problem solving.
