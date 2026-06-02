# Projectile Motion Simulator


import numpy as np
import math
import pygame
from pygame import gfxdraw
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
import random

# Constants
G = 9.81
SCREEN_WIDTH = 1400
SCREEN_HEIGHT = 800
FPS = 60

# Pygame Colors
SKY_TOP = (25, 25, 112)
SKY_BOTTOM = (135, 206, 235)
GROUND_COLOR = (34, 139, 34)
GROUND_DARK = (25, 100, 25)
TRAIL_COLOR = (255, 100, 50, 180)
BALL_COLOR = (255, 107, 53)
BALL_SHADOW = (200, 70, 20)
HUD_BG = (0, 0, 0, 180)
HUD_BORDER = (0, 255, 0)
HUD_TEXT = (0, 255, 0)
RESULT_BORDER = (255, 200, 0)
RESULT_TEXT = (255, 255, 255)
ARROW_COLOR = (255, 255, 0)
IMPACT_TEXT_COLOR = (255, 100, 50)


class Particle:
    """Individual particle for effects."""
    def __init__(self, x, y, vx, vy, life, color, size=3):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.color = color
        self.size = size
    
    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += G * dt * 0.1
        self.life -= dt
    
    @property
    def alpha(self):
        return int(255 * (self.life / self.max_life))
    
    @property
    def alive(self):
        return self.life > 0


class Projectile:
    """Class to handle projectile motion calculations and matplotlib visualization."""
    
    def __init__(self, velocity, angle, initial_height=0, air_resistance=False, drag_coefficient=0.47):
        self.v0 = velocity
        self.angle_deg = angle
        self.angle_rad = math.radians(angle)
        self.y0 = initial_height
        self.air_resistance = air_resistance
        self.drag_coefficient = drag_coefficient
        
        self.v0x = self.v0 * math.cos(self.angle_rad)
        self.v0y = self.v0 * math.sin(self.angle_rad)
        
        self.calculate_analytical()
        
        if self.air_resistance:
            self.calculate_with_drag()
    
    def calculate_analytical(self):
        """Calculate analytical solution for ideal projectile motion."""
        discriminant = self.v0y**2 + 2 * G * self.y0
        self.time_of_flight = (self.v0y + math.sqrt(discriminant)) / G
        
        self.time_to_max = self.v0y / G
        self.max_height = self.y0 + (self.v0y**2) / (2 * G)
        
        self.range = self.v0x * self.time_of_flight
        
        self.t_analytical = np.linspace(0, self.time_of_flight, 1000)
        self.x_analytical = self.v0x * self.t_analytical
        self.y_analytical = self.y0 + self.v0y * self.t_analytical - 0.5 * G * self.t_analytical**2
        
        self.vx_analytical = np.full_like(self.t_analytical, self.v0x)
        self.vy_analytical = self.v0y - G * self.t_analytical
        self.v_analytical = np.sqrt(self.vx_analytical**2 + self.vy_analytical**2)
    
    def calculate_with_drag(self, mass=1.0, cross_section_area=0.01, air_density=1.225):
        """
        Calculate projectile motion with air resistance using Euler method.
        
        Parameters:
        mass (float): Mass of projectile in kg
        cross_section_area (float): Cross-sectional area in m²
        air_density (float): Air density in kg/m³
        """
        # Drag constant: k = 0.5 * Cd * ρ * A
        k = 0.5 * self.drag_coefficient * air_density * cross_section_area
        
        # Time step for numerical integration
        dt = 0.001
        
        # Initial conditions
        x, y = 0, self.y0
        vx, vy = self.v0x, self.v0y
        
        # Store parameters for display
        self.drag_mass = mass
        self.drag_area = cross_section_area
        self.drag_air_density = air_density
        
        # Arrays to store results
        x_points, y_points = [x], [y]
        vx_points, vy_points = [vx], [vy]
        t_points = [0]
        
        # Euler integration until projectile hits ground
        t = 0
        while y >= 0:
            # Calculate velocity magnitude
            v = math.sqrt(vx**2 + vy**2)
            
            # Calculate accelerations
            ax = -(k/mass) * v * vx
            ay = -G - (k/mass) * v * vy
            
            # Update velocities
            vx += ax * dt
            vy += ay * dt
            
            # Update positions
            x += vx * dt
            y += vy * dt
            t += dt
            
            # Store data
            x_points.append(x)
            y_points.append(y)
            vx_points.append(vx)
            vy_points.append(vy)
            t_points.append(t)
            
            # Safety check for very long flights
            if t > 1000:
                break
        
        # Store numerical results
        self.t_numerical = np.array(t_points)
        self.x_numerical = np.array(x_points)
        self.y_numerical = np.array(y_points)
        self.vx_numerical = np.array(vx_points)
        self.vy_numerical = np.array(vy_points)
        self.v_numerical = np.sqrt(self.vx_numerical**2 + self.vy_numerical**2)
        
        # Numerical results
        self.time_of_flight_numerical = t
        self.range_numerical = x
        self.max_height_numerical = max(y_points)
    
    def print_results(self):
        """Display calculated results."""
        print("\n" + "="*50)
        print("PROJECTILE MOTION ANALYSIS RESULTS")
        print("="*50)
        print(f"Initial velocity: {self.v0:.2f} m/s")
        print(f"Launch angle: {self.angle_deg:.2f}°")
        print(f"Initial height: {self.y0:.2f} m")
        print(f"Gravity: {G} m/s²")
        print("-"*50)
        
        if not self.air_resistance:
            print("ANALYTICAL SOLUTION (No Air Resistance):")
            print(f"  Time of flight: {self.time_of_flight:.3f} s")
            print(f"  Maximum height: {self.max_height:.3f} m")
            print(f"  Range: {self.range:.3f} m")
            print(f"  Initial horizontal velocity: {self.v0x:.2f} m/s")
            print(f"  Initial vertical velocity: {self.v0y:.2f} m/s")
        else:
            print("WITH AIR RESISTANCE:")
            print(f"  Time of flight: {self.time_of_flight_numerical:.3f} s")
            print(f"  Maximum height: {self.max_height_numerical:.3f} m")
            print(f"  Range: {self.range_numerical:.3f} m")
            print(f"  Air resistance reduced range by: {((self.range - self.range_numerical)/self.range)*100:.1f}%")
            if hasattr(self, 'drag_mass'):
                print(f"  Drag parameters: mass={self.drag_mass}kg, area={self.drag_area}m², Cd={self.drag_coefficient}")
    
    def plot_trajectory(self, save=True):
        """Plot the projectile trajectory."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Trajectory plot
        ax1.plot(self.x_analytical, self.y_analytical, 'b-', linewidth=2, label='Ideal (no drag)')
        if self.air_resistance:
            ax1.plot(self.x_numerical, self.y_numerical, 'r--', linewidth=2, label='With air resistance')
        
        ax1.set_xlabel('Horizontal Distance (m)', fontsize=12)
        ax1.set_ylabel('Height (m)', fontsize=12)
        ax1.set_title('Projectile Trajectory', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.axhline(y=0, color='k', linewidth=1)
        ax1.set_aspect('equal' if self.range < 100 else 'auto')
        
        # Add key points with proper legend entries
        launch_point = ax1.plot(0, self.y0, 'go', markersize=8, label='Launch point')[0]
        
        # Landing point
        landing_range = self.range_numerical if self.air_resistance else self.range
        landing_point = ax1.plot(landing_range, 0, 'ko', markersize=8, label='Landing point')[0]
        
        # Re-create legend with all points
        ax1.legend()
        
        # Height vs Time plot
        ax2.plot(self.t_analytical, self.y_analytical, 'b-', linewidth=2, label='Ideal')
        if self.air_resistance:
            ax2.plot(self.t_numerical, self.y_numerical, 'r--', linewidth=2, label='With drag')
        
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('Height (m)', fontsize=12)
        ax2.set_title('Height vs Time', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add annotation for max height
        if self.max_height > self.y0:
            ax2.axhline(y=self.max_height, color='gray', linestyle=':', alpha=0.5)
            ax2.text(self.time_to_max, self.max_height + self.max_height*0.02, 
                    f'Max: {self.max_height:.1f}m', ha='center', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            plt.savefig('figures/trajectory_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_velocities(self, save=True):
        """Plot velocity components over time."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Horizontal velocity
        ax1.plot(self.t_analytical, self.vx_analytical, 'b-', linewidth=2, label='vx (ideal)')
        if self.air_resistance:
            ax1.plot(self.t_numerical, self.vx_numerical, 'r--', linewidth=2, label='vx (drag)')
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('Horizontal Velocity (m/s)', fontsize=12)
        ax1.set_title('Horizontal Velocity vs Time', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Vertical velocity
        ax2.plot(self.t_analytical, self.vy_analytical, 'b-', linewidth=2, label='vy (ideal)')
        if self.air_resistance:
            ax2.plot(self.t_numerical, self.vy_numerical, 'r--', linewidth=2, label='vy (drag)')
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('Vertical Velocity (m/s)', fontsize=12)
        ax2.set_title('Vertical Velocity vs Time', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        if save:
            plt.savefig('figures/velocity_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()


class ProjectileSimulator:
    """Pygame-based simulator with game-quality visualization."""
    
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Projectile Motion Simulator")
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_large = pygame.font.Font(None, 48)
        self.font_hud = pygame.font.SysFont('monospace', 20, bold=True)
        
        # Speed control
        self.speed_multiplier = 1.0
        self.base_fps = FPS
        
        self.reset()
    
    def reset(self):
        """Reset simulation state."""
        self.trail_points = []
        self.particles = []
        self.simulation_time = 0
        self.running = True
        self.paused = False
        self.show_vectors = True
        self.show_grid = True
        self.impact_occurred = False
        self.final_results = {}
    
    def calculate_trajectory(self, v0, angle_deg, y0, with_drag=False):
        """Pre-calculate the full trajectory."""
        angle_rad = math.radians(angle_deg)
        v0x = v0 * math.cos(angle_rad)
        v0y = v0 * math.sin(angle_rad)
        
        if not with_drag:
            discriminant = v0y**2 + 2 * G * y0
            t_flight = (v0y + math.sqrt(discriminant)) / G
            t = np.linspace(0, t_flight, 500)
            x = v0x * t
            y = y0 + v0y * t - 0.5 * G * t**2
            return x, y, t, t_flight, v0x, v0y
        else:
            dt = 0.005
            k = 0.5 * 0.47 * 1.225 * 0.01 / 1.0
            
            x, y = 0, y0
            vx, vy = v0x, v0y
            t = 0
            
            x_points, y_points, t_points = [x], [y], [t]
            
            while y >= 0 and t < 100:
                v = math.sqrt(vx**2 + vy**2)
                ax = -k * v * vx
                ay = -G - k * v * vy
                
                vx += ax * dt
                vy += ay * dt
                x += vx * dt
                y += vy * dt
                t += dt
                
                x_points.append(x)
                y_points.append(y)
                t_points.append(t)
            
            return np.array(x_points), np.array(y_points), np.array(t_points), t, v0x, v0y
    
    def world_to_screen(self, world_x, world_y, scale, offset_x, offset_y):
        """Convert world coordinates to screen coordinates."""
        screen_x = int(world_x * scale + offset_x)
        screen_y = int(SCREEN_HEIGHT - (world_y * scale + offset_y))
        return screen_x, screen_y
    
    def draw_sky(self):
        """Draw gradient sky."""
        for y in range(SCREEN_HEIGHT):
            ratio = y / SCREEN_HEIGHT
            r = int(SKY_TOP[0] * (1 - ratio) + SKY_BOTTOM[0] * ratio)
            g = int(SKY_TOP[1] * (1 - ratio) + SKY_BOTTOM[1] * ratio)
            b = int(SKY_TOP[2] * (1 - ratio) + SKY_BOTTOM[2] * ratio)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))
    
    def draw_ground(self, ground_screen_y):
        """Draw ground with texture."""
        pygame.draw.rect(self.screen, GROUND_COLOR, 
                        (0, ground_screen_y, SCREEN_WIDTH, SCREEN_HEIGHT - ground_screen_y))
        pygame.draw.line(self.screen, GROUND_DARK, 
                        (0, ground_screen_y), (SCREEN_WIDTH, ground_screen_y), 4)
        
        random.seed(42)
        for _ in range(100):
            x = random.randint(0, SCREEN_WIDTH)
            y = random.randint(ground_screen_y + 10, SCREEN_HEIGHT - 10)
            shade = random.randint(30, 60)
            pygame.draw.circle(self.screen, (20, shade, 20), (x, y), 2)
    
    def draw_grid(self, scale, offset_x, offset_y, ground_screen_y, max_range, max_height):
        """Draw coordinate grid with adaptive spacing."""
        if not self.show_grid:
            return
        
        # Adaptive grid spacing based on scale
        if scale > 50:  # Very small world
            grid_spacing = 1
        elif scale > 20:  # Small world
            grid_spacing = 5
        elif scale > 5:  # Medium world
            grid_spacing = 10
        elif scale > 2:  # Large world
            grid_spacing = 25
        else:  # Very large world
            grid_spacing = 50
        
        # Draw vertical grid lines
        world_x = 0
        while world_x <= max_range * 1.1:
            screen_x, _ = self.world_to_screen(world_x, 0, scale, offset_x, offset_y)
            if 0 <= screen_x <= SCREEN_WIDTH:
                # Major grid lines
                pygame.draw.line(self.screen, (200, 200, 200, 40), 
                               (screen_x, 0), (screen_x, ground_screen_y), 1)
                
                # Label major grid lines
                if world_x % (grid_spacing * 5) == 0 or world_x == 0:
                    label = self.font_small.render(f"{world_x:.0f}m", True, (200, 200, 200))
                    self.screen.blit(label, (screen_x + 3, ground_screen_y + 5))
            world_x += grid_spacing
        
        # Draw horizontal grid lines
        world_y = 0
        while world_y <= max_height * 1.1:
            _, screen_y = self.world_to_screen(0, world_y, scale, offset_x, offset_y)
            if ground_screen_y >= screen_y >= 0:
                # Major grid lines
                pygame.draw.line(self.screen, (200, 200, 200, 40), 
                               (0, screen_y), (SCREEN_WIDTH, screen_y), 1)
                
                # Label major grid lines
                if world_y % (grid_spacing * 2) == 0 or world_y == 0:
                    label = self.font_small.render(f"{world_y:.0f}m", True, (200, 200, 200))
                    self.screen.blit(label, (5, screen_y - 15))
            world_y += grid_spacing
    
    def draw_trail(self, points, scale, offset_x, offset_y):
        """Draw motion trail with fading effect."""
        if len(points) < 2:
            return
        
        for i in range(len(points) - 1):
            alpha = int(150 * (i / len(points)))
            x1, y1 = self.world_to_screen(points[i][0], points[i][1], scale, offset_x, offset_y)
            x2, y2 = self.world_to_screen(points[i+1][0], points[i+1][1], scale, offset_x, offset_y)
            
            if 0 <= x1 <= SCREEN_WIDTH and 0 <= y1 <= SCREEN_HEIGHT:
                color = (*TRAIL_COLOR[:3], alpha)
                try:
                    pygame.draw.line(self.screen, color, (x1, y1), (x2, y2), 3)
                except:
                    pass
    
    def draw_ball(self, world_x, world_y, scale, offset_x, offset_y):
        """Draw projectile ball with 3D shading."""
        screen_x, screen_y = self.world_to_screen(world_x, world_y, scale, offset_x, offset_y)
        radius = max(8, int(0.5 * scale))
        
        if 0 <= screen_x <= SCREEN_WIDTH and 0 <= screen_y <= SCREEN_HEIGHT:
            pygame.draw.circle(self.screen, BALL_SHADOW, 
                             (screen_x + 2, screen_y + 2), radius)
            pygame.draw.circle(self.screen, BALL_COLOR, (screen_x, screen_y), radius)
            highlight_radius = int(radius * 0.4)
            pygame.draw.circle(self.screen, (255, 180, 130), 
                             (screen_x - radius//3, screen_y - radius//3), 
                             highlight_radius)
            pygame.draw.circle(self.screen, (180, 60, 20), (screen_x, screen_y), radius, 2)
    
    def draw_velocity_arrow(self, world_x, world_y, vx, vy, scale, offset_x, offset_y):
        """Draw velocity vector arrow."""
        if not self.show_vectors:
            return
        
        screen_x, screen_y = self.world_to_screen(world_x, world_y, scale, offset_x, offset_y)
        arrow_scale = scale * 2
        end_x = screen_x + int(vx * arrow_scale)
        end_y = screen_y - int(vy * arrow_scale)
        
        pygame.draw.line(self.screen, ARROW_COLOR, (screen_x, screen_y), (end_x, end_y), 3)
        
        angle = math.atan2(-(end_y - screen_y), end_x - screen_x)
        arrow_length = 15
        pygame.draw.line(self.screen, ARROW_COLOR, (end_x, end_y),
                        (end_x - arrow_length * math.cos(angle - math.pi/6),
                         end_y + arrow_length * math.sin(angle - math.pi/6)), 3)
        pygame.draw.line(self.screen, ARROW_COLOR, (end_x, end_y),
                        (end_x - arrow_length * math.cos(angle + math.pi/6),
                         end_y + arrow_length * math.sin(angle + math.pi/6)), 3)
    
    def draw_hud(self, world_x, world_y, vx, vy, time, scale):
        """Draw heads-up display with telemetry."""
        hud_rect = pygame.Rect(SCREEN_WIDTH - 320, 20, 300, 180)
        hud_surface = pygame.Surface((hud_rect.width, hud_rect.height), pygame.SRCALPHA)
        pygame.draw.rect(hud_surface, HUD_BG, hud_surface.get_rect(), border_radius=10)
        pygame.draw.rect(hud_surface, HUD_BORDER, hud_surface.get_rect(), 2, border_radius=10)
        self.screen.blit(hud_surface, hud_rect)
        
        title = self.font_medium.render("TELEMETRY", True, HUD_TEXT)
        self.screen.blit(title, (hud_rect.x + 15, hud_rect.y + 10))
        
        speed = math.sqrt(vx**2 + vy**2)
        angle = math.degrees(math.atan2(vy, vx))
        
        data_lines = [
            f"TIME:    {time:.2f} s",
            f"POS X:   {world_x:.1f} m",
            f"POS Y:   {world_y:.1f} m",
            f"SPEED:   {speed:.1f} m/s",
            f"ANGLE:   {angle:.1f}°",
            f"SCALE:   {scale:.1f} px/m"
        ]
        
        for i, line in enumerate(data_lines):
            text = self.font_hud.render(line, True, HUD_TEXT)
            self.screen.blit(text, (hud_rect.x + 15, hud_rect.y + 45 + i * 22))
    
    def draw_results_box(self, results):
        """Draw results box after impact."""
        result_rect = pygame.Rect(SCREEN_WIDTH - 350, 20, 330, 220)
        result_surface = pygame.Surface((result_rect.width, result_rect.height), pygame.SRCALPHA)
        pygame.draw.rect(result_surface, (0, 0, 0, 200), result_surface.get_rect(), border_radius=10)
        pygame.draw.rect(result_surface, RESULT_BORDER, result_surface.get_rect(), 3, border_radius=10)
        self.screen.blit(result_surface, result_rect)
        
        title = self.font_medium.render("FLIGHT RESULTS", True, RESULT_BORDER)
        self.screen.blit(title, (result_rect.x + 15, result_rect.y + 10))
        
        result_lines = [
            f"TIME OF FLIGHT: {results['time']:.2f} s",
            f"MAX HEIGHT:     {results['max_h']:.2f} m",
            f"RANGE:          {results['range']:.2f} m",
            f"INITIAL VEL:    {results['v0']:.2f} m/s",
            f"LAUNCH ANGLE:   {results['angle']:.1f}°",
            f"INITIAL HEIGHT: {results['y0']:.2f} m",
            f"AIR RESISTANCE: {'ON' if results['drag'] else 'OFF'}"
        ]
        
        for i, line in enumerate(result_lines):
            text = self.font_hud.render(line, True, RESULT_TEXT)
            self.screen.blit(text, (result_rect.x + 15, result_rect.y + 45 + i * 22))
    
    def draw_speed_controls(self):
        """Draw speed control indicators."""
        controls = [
            f"SPEED: {self.speed_multiplier:.1f}x",
            "[1] 0.25x  [2] 0.5x  [3] 1x  [4] 2x  [5] 4x"
        ]
        
        for i, control in enumerate(controls):
            text = self.font_small.render(control, True, (200, 200, 200))
            self.screen.blit(text, (20, SCREEN_HEIGHT - 60 + i * 22))
        
        # Other controls
        other_controls = [
            "SPACE: Pause",
            "V: Toggle vectors",
            "G: Toggle grid",
            "R: Reset",
            "ESC: Exit"
        ]
        
        for i, control in enumerate(other_controls):
            text = self.font_small.render(control, True, (200, 200, 200))
            self.screen.blit(text, (20, SCREEN_HEIGHT - 160 + i * 22))
    
    def create_particles(self, world_x, world_y, count, color):
        """Create particle burst."""
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(5, 20)
            vx = speed * math.cos(angle)
            vy = speed * math.sin(angle)
            life = random.uniform(0.5, 2.0)
            size = random.uniform(2, 6)
            self.particles.append(Particle(world_x, world_y, vx, vy, life, color, size))
    
    def draw_particles(self, scale, offset_x, offset_y):
        """Draw all active particles."""
        for particle in self.particles:
            screen_x, screen_y = self.world_to_screen(particle.x, particle.y, scale, offset_x, offset_y)
            if 0 <= screen_x <= SCREEN_WIDTH and 0 <= screen_y <= SCREEN_HEIGHT:
                color = (*particle.color, particle.alpha)
                try:
                    pygame.draw.circle(self.screen, color, (screen_x, screen_y), int(particle.size))
                except:
                    pass
    
    def draw_launch_marker(self, y0, scale, offset_x, offset_y):
        """Draw launch position marker."""
        screen_x, screen_y = self.world_to_screen(0, y0, scale, offset_x, offset_y)
        pygame.draw.rect(self.screen, (128, 128, 128),
                        (screen_x - 15, screen_y - 5, 30, 10))
        pygame.draw.circle(self.screen, (255, 255, 0), (screen_x, screen_y), 6)
        pygame.draw.circle(self.screen, (200, 200, 0), (screen_x, screen_y), 6, 2)
    
    def run(self, v0, angle_deg, y0, with_drag):
        """Main simulation loop with given parameters."""
        # Calculate trajectory
        x_traj, y_traj, t_traj, t_flight, v0x_init, v0y_init = self.calculate_trajectory(v0, angle_deg, y0, with_drag)
        
        # Calculate scale
        max_range = max(x_traj)
        max_height = max(y_traj)
        scale_x = (SCREEN_WIDTH * 0.8) / max_range if max_range > 0 else 1
        scale_y = (SCREEN_HEIGHT * 0.7) / max_height if max_height > 0 else 1
        scale = min(scale_x, scale_y)
        
        # Calculate offsets
        offset_x = SCREEN_WIDTH * 0.1
        offset_y = SCREEN_HEIGHT * 0.12
        
        # Ground position
        _, ground_screen_y = self.world_to_screen(0, 0, scale, offset_x, offset_y)
        
        # Store results for later display
        self.final_results = {
            'time': t_flight,
            'max_h': max_height,
            'range': max_range,
            'v0': v0,
            'angle': angle_deg,
            'y0': y0,
            'drag': with_drag
        }
        
        print(f"\nSimulation results:")
        print(f"  Time of flight: {t_flight:.2f} s")
        print(f"  Maximum height: {max_height:.2f} m")
        print(f"  Range: {max_range:.2f} m")
        print(f"\nClose window or press ESC to exit simulation.")
        print(f"Speed controls: Press 1-5 to change animation speed")
        
        # Simulation variables
        trajectory_index = 0
        self.trail_points = []
        self.particles = []
        simulation_time = 0
        dt = 0.016
        launched = False
        self.impact_occurred = False
        
        # Pygame loop
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_v:
                        self.show_vectors = not self.show_vectors
                    elif event.key == pygame.K_g:
                        self.show_grid = not self.show_grid
                    elif event.key == pygame.K_r:
                        self.trail_points = []
                        self.particles = []
                        trajectory_index = 0
                        simulation_time = 0
                        launched = False
                        self.impact_occurred = False
                    # Speed controls
                    elif event.key == pygame.K_1:
                        self.speed_multiplier = 0.25
                    elif event.key == pygame.K_2:
                        self.speed_multiplier = 0.5
                    elif event.key == pygame.K_3:
                        self.speed_multiplier = 1.0
                    elif event.key == pygame.K_4:
                        self.speed_multiplier = 2.0
                    elif event.key == pygame.K_5:
                        self.speed_multiplier = 4.0
            
            if self.paused:
                continue
            
            # Apply speed multiplier
            effective_dt = dt * self.speed_multiplier
            
            if trajectory_index < len(x_traj):
                simulation_time += effective_dt
                
                while trajectory_index < len(t_traj) and t_traj[trajectory_index] < simulation_time:
                    trajectory_index += 1
                
                if trajectory_index < len(x_traj):
                    current_x = x_traj[trajectory_index]
                    current_y = y_traj[trajectory_index]
                    
                    self.trail_points.append((current_x, current_y))
                    
                    if trajectory_index < len(x_traj) - 1:
                        vx = (x_traj[trajectory_index + 1] - x_traj[trajectory_index - 1]) / (t_traj[1] * 2) if trajectory_index > 0 else v0x_init
                        vy = (y_traj[trajectory_index + 1] - y_traj[trajectory_index - 1]) / (t_traj[1] * 2) if trajectory_index > 0 else v0y_init
                    else:
                        vx, vy = 0, 0
                    
                    if not launched:
                        self.create_particles(0, y0, 30, (255, 200, 100))
                        launched = True
                else:
                    # Just reached the end
                    if not self.impact_occurred:
                        self.create_particles(current_x, current_y, 40, (139, 115, 85))
                        self.impact_occurred = True
            else:
                current_x = x_traj[-1]
                current_y = 0
                vx, vy = 0, 0
                if not self.impact_occurred:
                    self.create_particles(current_x, current_y, 40, (139, 115, 85))
                    self.impact_occurred = True
            
            for particle in self.particles[:]:
                particle.update(effective_dt)
                if not particle.alive:
                    self.particles.remove(particle)
            
            self.draw_sky()
            self.draw_grid(scale, offset_x, offset_y, ground_screen_y, max_range, max_height)
            self.draw_ground(ground_screen_y)
            self.draw_launch_marker(y0, scale, offset_x, offset_y)
            self.draw_trail(self.trail_points, scale, offset_x, offset_y)
            
            if trajectory_index < len(x_traj):
                self.draw_ball(current_x, current_y, scale, offset_x, offset_y)
                self.draw_velocity_arrow(current_x, current_y, vx, vy, scale, offset_x, offset_y)
                self.draw_hud(current_x, current_y, vx, vy, simulation_time, scale)
            else:
                # Show results box after impact
                self.draw_results_box(self.final_results)
                # Draw impact text
                text = self.font_large.render("IMPACT", True, IMPACT_TEXT_COLOR)
                text_rect = text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 3))
                self.screen.blit(text, text_rect)
            
            self.draw_particles(scale, offset_x, offset_y)
            self.draw_speed_controls()
            
            pygame.display.flip()
            self.clock.tick(FPS)
        
        pygame.quit()


def get_user_input():
    """Get validated user input for projectile parameters."""
    print("\n" + "="*50)
    print("    PROJECTILE MOTION SIMULATOR")
    print("="*50)
    
    while True:
        try:
            velocity = float(input("\nEnter initial velocity (m/s, positive): "))
            if velocity <= 0:
                print("Velocity must be positive!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    while True:
        try:
            angle = float(input("Enter launch angle (degrees, 0-90): "))
            if angle < 0 or angle > 90:
                print("Angle must be between 0 and 90 degrees!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    while True:
        try:
            height = float(input("Enter initial height (m, default 0): ") or "0")
            if height < 0:
                print("Height must be non-negative!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    air_resistance = input("Include air resistance? (y/n, default n): ").lower() == 'y'
    
    drag_params = None
    if air_resistance:
        print("\n--- Air Resistance Parameters ---")
        try:
            mass = float(input("  Projectile mass (kg, default 1.0): ") or "1.0")
            area = float(input("  Cross-sectional area (m², default 0.01): ") or "0.01")
            density = float(input("  Air density (kg/m³, default 1.225): ") or "1.225")
            cd = float(input("  Drag coefficient (default 0.47 for sphere): ") or "0.47")
            drag_params = {'mass': mass, 'area': area, 'density': density, 'cd': cd}
        except ValueError:
            print("Invalid input! Using default values.")
            drag_params = {'mass': 1.0, 'area': 0.01, 'density': 1.225, 'cd': 0.47}
    
    return velocity, angle, height, air_resistance, drag_params


def main():
    """Main program execution."""
    # Get user input
    velocity, angle, height, air_resistance, drag_params = get_user_input()
    
    # Create projectile object
    if air_resistance and drag_params:
        projectile = Projectile(velocity, angle, height, air_resistance, drag_params['cd'])
        # Override drag calculation with custom parameters
        projectile.calculate_with_drag(drag_params['mass'], drag_params['area'], drag_params['density'])
    else:
        projectile = Projectile(velocity, angle, height, air_resistance)
    
    # Display results
    projectile.print_results()
    
    # Generate matplotlib plots
    print("\nGenerating trajectory plots...")
    projectile.plot_trajectory(save=True)
    
    print("Generating velocity plots...")
    projectile.plot_velocities(save=True)
    
    # Run Pygame simulation
    print("\n" + "="*50)
    print("Starting 3D simulation...")
    print("="*50)
    
    sim = ProjectileSimulator()
    sim.run(velocity, angle, height, air_resistance)
    
    print("\nSimulation complete! Check the 'figures' folder for saved plots.")
    print("Thank you for using the Projectile Motion Simulator!")


if __name__ == "__main__":
    import os
    os.makedirs('figures', exist_ok=True)
    
    main()